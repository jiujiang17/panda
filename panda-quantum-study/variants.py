"""Q2 adapter. Keep the files fingerprinted by existing B and Q1 runs unchanged."""
from io import BytesIO
from zipfile import ZipFile

import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

import train
from policy import NETWORK, load_policy as load_original
from quantum_layer import QuantumCritic
from reach_reward import RelativeReachEnv

ENVIRONMENTS = {**train.ENVIRONMENTS, "Q2": RelativeReachEnv}


class FourReadoutCritic(QuantumCritic):
    """13 -> 64 -> 4 angles -> 2 layers -> 4 Z expectation values."""
    def __init__(self):
        super().__init__(features=13, qubits=4, layers=2)
        self.encoder = nn.Sequential(nn.Linear(13, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, observations):
        angles = torch.atan(self.encoder(observations))
        # CleanQRL's "actor" switch only selects the list of measured wires.
        # The circuit is still exclusively in the critic. It returns Z0, Z1, Z2, Z3.
        zs = self.circuit(angles, self.input_scaling, self.weights,
                          self.qubits, self.layers, self.qubits, self.qubits, "actor")
        return torch.stack(zs, dim=1).to(observations.dtype)


class Q2Policy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.features_dim != 13 or self.action_space.shape != (7,):
            raise ValueError("Expected 13 B observations and 7 joint actions")
        # Match the original Actor's initial weights and its sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.mlp_extractor.value_net = FourReadoutCritic()
            self.mlp_extractor.latent_dim_vf = 4
            self.value_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 1))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)


def build_ppo(env, seed, mode):
    if mode != "Q2":
        return train.build_ppo(env, seed, mode)
    return PPO(Q2Policy, env, policy_kwargs=NETWORK, n_steps=512, batch_size=256,
               n_epochs=10, gamma=.99, learning_rate=2e-4, device="cpu",
               seed=seed, verbose=0)


def load_policy(env, path, mode):
    if mode != "Q2":
        return load_original(env, path)
    torch.set_num_threads(1)
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu",
                             weights_only=True)
    policy = Q2Policy(env.observation_space, env.action_space, lambda _: 0., **NETWORK)
    policy.load_state_dict(weights, strict=True)
    return policy.eval()
