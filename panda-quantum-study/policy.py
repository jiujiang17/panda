"""B 组的经典 Actor 和 Q1 的量子 Critic。"""
from io import BytesIO
from zipfile import ZipFile

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from quantum_layer import QuantumCritic

NETWORK = dict(activation_fn=torch.nn.ReLU, net_arch=dict(pi=[256, 128], vf=[256, 128]))


class QuantumPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        # 先按 B 组的顺序初始化，确保同一随机种子的 Actor 权重逐项一致。
        super()._build(lr_schedule)
        if self.features_dim != 13 or self.action_space.shape != (7,):
            raise ValueError("Q1 expects a 13D observation and 7 joint actions")
        with torch.random.fork_rng(devices=[]):
            self.mlp_extractor.value_net = QuantumCritic(self.features_dim)
            self.mlp_extractor.latent_dim_vf = 1
            # 用可训练的仿射读出替代上游标量乘法，避免把回报强制限制在 [-1,1]。
            self.value_net = torch.nn.Linear(1, 1)
            torch.nn.init.ones_(self.value_net.weight)
            torch.nn.init.zeros_(self.value_net.bias)
        # 旧优化器引用了已移除的经典 Critic，需要重新绑定新参数。
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


def load_policy(env, path):
    torch.set_num_threads(1)
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu",
                             weights_only=True)
    cls = QuantumPolicy if "mlp_extractor.value_net.weights" in weights else ActorCriticPolicy
    policy = cls(env.observation_space, env.action_space, lambda _: 0., **NETWORK)
    policy.load_state_dict(weights, strict=True)
    return policy.eval()
