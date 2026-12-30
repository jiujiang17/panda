"""只读取原 SB3 压缩包里的网络权重，兼容旧 gym 保存的模型。"""
from zipfile import ZipFile
from io import BytesIO

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from reach_env import ROOT

DEFAULT = ROOT / "panda_ppo_reach_target.zip"
NETWORK = dict(activation_fn=torch.nn.ReLU, net_arch=dict(pi=[256, 128], vf=[256, 128]))


def load_policy(env, path=DEFAULT):
    torch.set_num_threads(1)
    policy = ActorCriticPolicy(env.observation_space, env.action_space, lambda _: 0., **NETWORK)
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu",
                             weights_only=True)
    policy.load_state_dict(weights)
    policy.eval()
    return policy

