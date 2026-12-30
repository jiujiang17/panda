"""训练同结构的 PPO 策略，默认从头开始。"""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from policy import NETWORK, load_policy
from reach_env import ROOT, PandaReachEnv
from reach_reward import ProgressReachEnv


ENVIRONMENTS = {"original": PandaReachEnv, "progress": ProgressReachEnv}


def build_ppo(env, seed, verbose=1):
    return PPO("MlpPolicy", env, policy_kwargs=NETWORK, n_steps=512, batch_size=256,
               gamma=0.99, learning_rate=2e-4, device="cpu", seed=seed, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--reward", choices=ENVIRONMENTS, default="original")
    parser.add_argument("--init", help="可选，用已有 zip 中的网络权重初始化")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "trained.zip",
                        help="输出文件，默认 checkpoints/trained.zip")
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1:
        parser.error("训练步数和环境数量必须大于零")
    if args.out.suffix != ".zip" or args.out.exists():
        parser.error("请指定一个尚不存在的 .zip 输出文件")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = make_vec_env(ENVIRONMENTS[args.reward], n_envs=args.envs, seed=42)
    try:
        model = build_ppo(env, seed=42)
        if args.init:
            model.policy.load_state_dict(load_policy(env, args.init).state_dict())
        model.learn(total_timesteps=args.steps)
        model.save(args.out)
        print(f"已保存模型：{args.out.resolve()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
