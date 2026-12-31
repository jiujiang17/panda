"""输入世界坐标，观看 Panda 末端到点。"""
import argparse
import time
from pathlib import Path
from contextlib import nullcontext

import mujoco
import numpy as np

from reach_env import ROOT
from reach_reward import RelativeReachEnv
from residual_policy import POLICIES, load_policy as load_residual
from variants import ENVIRONMENTS as GROUPS, load_policy


def show_goal(viewer, goal):
    with viewer.lock():
        viewer.cam.lookat[:] = [0.32, 0, 0.35]
        viewer.cam.distance = 1.65
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -24
        scene = viewer.user_scn
        mujoco.mjv_initGeom(scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.018), goal, np.eye(3).ravel(),
                            np.array([0.1, 0.55, 1., 0.7], dtype=np.float32))
        scene.ngeom = 1
    viewer.sync()


def reach(env, goal, policy, viewer=None, seed=42):
    obs, info = env.reset(seed=seed, options={"goal": goal})
    if viewer:
        show_goal(viewer, env.goal)
    print("目标 (m)", env.goal)
    best = info["distance_to_goal"]
    while not info["is_success"]:
        if viewer and not viewer.is_running():
            return False
        action = policy.predict(obs, deterministic=True)[0]
        obs, _, done, timeout, info = env.step(action)
        best = min(best, info["distance_to_goal"])
        if viewer and (env.steps % 4 == 0 or done or timeout):
            viewer.sync()
            time.sleep(0.016)
        if done or timeout:
            break
    print("到达" if info["is_success"] else "未到达", "末端 (m)", info["ee_pos"],
          f"最近距离 {1000*best:.2f} mm，共 {env.steps} 步")
    return info["is_success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    goals = parser.add_mutually_exclusive_group()
    goals.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "Z"),
                       default=[0.5, 0.3, 0.25])
    goals.add_argument("--random", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group", choices=[*GROUPS, *POLICIES], default="Q1")
    parser.add_argument("--train-seed", type=int, default=42, help="R/Q3 模型的训练种子")
    parser.add_argument("--steps", type=int, default=32768, help="模型文件标注的计划步数")
    parser.add_argument("--headless", action="store_true", help="无窗口测试")
    parser.add_argument("--folder", type=Path, help="旧组指定各组的父目录，R/Q3 指定存档所在目录")
    args = parser.parse_args()
    if args.group in POLICIES:
        folder = args.folder or ROOT / "checkpoints" / args.group / f"seed_{args.train_seed}"
        env_type, loader = RelativeReachEnv, load_residual
    else:
        folder = (args.folder or ROOT / "checkpoints" / "pilot") / args.group
        env_type, loader = GROUPS[args.group], load_policy
    weights = folder / f"step_{args.steps}.zip"
    if not weights.exists():
        parser.error(f"模型不存在 {weights}")
    print("纯 PPO", weights)
    env = env_type()
    policy = loader(env, weights, args.group)
    window = nullcontext()
    if not args.headless:
        from mujoco.viewer import launch_passive
        window = launch_passive(env.model, env.data)
    with window as viewer:
        reach(env, None if args.random else args.goal, policy, viewer, args.seed)
        if viewer:
            print("仿真已暂停，关闭窗口退出。")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.04)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
