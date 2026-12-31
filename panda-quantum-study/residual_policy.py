"""PPO with B's full actor and critic plus a matched R or Q3 value residual."""
import math
from io import BytesIO
from zipfile import ZipFile

import pennylane as qml
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from policy import NETWORK
from third_party.cleanqrl.circuit import parameterized_quantum_circuit

ALPHA = 0.1


class FourZCore(nn.Module):
    """The same two circuit layers and four Pauli-Z measurements as Q2."""

    def __init__(self):
        super().__init__()
        self.input_scaling = nn.Parameter(torch.ones(2, 8))
        self.weights = nn.Parameter(torch.empty(2, 8).uniform_(-math.pi, math.pi))
        # Analytic expectation values need no samples. Avoid drawing a device
        # seed from NumPy's global PPO minibatch shuffle stream.
        self.circuit = qml.QNode(
            parameterized_quantum_circuit, qml.device("default.qubit", wires=4, seed=0),
            interface="torch", diff_method="backprop",
        )

    def forward(self, angles):
        # CleanQRL's "actor" flag requests all four Z values. Only the critic uses them.
        zs = self.circuit(angles, self.input_scaling, self.weights, 4, 2, 4, 4, "actor")
        return torch.stack(zs, dim=1).to(angles.dtype)


class ValueResidual(nn.Module):
    def __init__(self, group):
        super().__init__()
        # Initialize both shared parts before the 32-parameter group-specific core.
        self.encoder = nn.Sequential(nn.Linear(13, 64), nn.ReLU(), nn.Linear(64, 4))
        self.readout = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        if group == "R":
            self.core = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Tanh(),
                                      nn.Linear(4, 4, bias=False), nn.Tanh())
        elif group == "Q3":
            self.core = FourZCore()
        else:
            raise ValueError(f"Unknown residual group: {group}")

    def forward(self, obs):
        angles = torch.atan(self.encoder(obs.float()))
        return self.readout(self.core(angles))


class ResidualPolicy(ActorCriticPolicy):
    group: str

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.observation_space.shape != (13,) or self.action_space.shape != (7,):
            raise ValueError("Expected B's 13 observations and 7 joint actions")
        # Start with B's parameters, values and sampling RNG. The first update
        # learns the final readout, then gradients also reach the core and encoder.
        with torch.random.fork_rng(devices=[]):
            self.residual = ValueResidual(self.group)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    # SB3 uses separate entry points for rollout, PPO minibatches and bootstrap.
    # Actor-only predict() runs the original network without the residual.
    def forward(self, obs, deterministic=False):
        actions, values, log_prob = super().forward(obs, deterministic=deterministic)
        return actions, values + ALPHA * self.residual(obs), log_prob

    def evaluate_actions(self, obs, actions):
        values, log_prob, entropy = super().evaluate_actions(obs, actions)
        return values + ALPHA * self.residual(obs), log_prob, entropy

    def predict_values(self, obs):
        return super().predict_values(obs) + ALPHA * self.residual(obs)


class RPolicy(ResidualPolicy):
    group = "R"


class Q3Policy(ResidualPolicy):
    group = "Q3"


POLICIES = {"R": RPolicy, "Q3": Q3Policy}


def build_ppo(env, seed, group):
    return PPO(POLICIES[group], env, policy_kwargs=NETWORK, n_steps=512, batch_size=256,
               n_epochs=10, gamma=0.99, learning_rate=2e-4, device="cpu",
               seed=seed, verbose=0)


def load_policy(env, path, group):
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu",
                             weights_only=True)
    with torch.random.fork_rng(devices=[]):
        policy = POLICIES[group](env.observation_space, env.action_space, lambda _: 0., **NETWORK)
    policy.load_state_dict(weights, strict=True)
    return policy.eval()
