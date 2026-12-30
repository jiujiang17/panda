"""B 和 Q1 共用同一个物理环境、奖励函数、Actor 和 PPO 超参数。"""
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from policy import NETWORK, QuantumPolicy
from reach_reward import RelativeReachEnv

ENVIRONMENTS = {"B": RelativeReachEnv, "Q1": RelativeReachEnv}


def build_ppo(env, seed, mode):
    policy = QuantumPolicy if mode == "Q1" else "MlpPolicy"
    return PPO(policy, env, policy_kwargs=NETWORK, n_steps=512, batch_size=256,
               n_epochs=10, gamma=0.99, learning_rate=2e-4, device="cpu",
               seed=seed, verbose=0)
