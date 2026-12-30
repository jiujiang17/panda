"""训练同结构的 PPO 策略，默认从头开始。"""
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from policy import NETWORK
from reach_env import ROOT
from reach_reward import CONTROLS


ENVIRONMENTS = CONTROLS


def build_ppo(env, seed, verbose=1):
    return PPO("MlpPolicy", env, policy_kwargs=NETWORK, n_steps=512, batch_size=256,
               gamma=0.99, learning_rate=2e-4, device="cpu", seed=seed, verbose=verbose)


# 从 reward_study.py 启动配对训练。
