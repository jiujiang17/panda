"""输入世界坐标，观看 Panda 末端到点。"""
import argparse
import time
from contextlib import nullcontext

import mujoco
import numpy as np

from reach_env import PandaReachEnv


def ik_action(env):
    """阻尼最小二乘逆运动学。关节目标仍交给位置执行器执行。"""
    jac = np.zeros((3, env.model.nv))
    mujoco.mj_jacBody(env.model, env.data, jac, None, env.ee.id)
    J = jac[:, :7]
    error = env.goal - env.ee.xpos
    dq = J.T @ np.linalg.solve(J @ J.T + 0.04**2 * np.eye(3), error)
    dq *= min(0.45, 0.09 / max(np.max(np.abs(dq)), 1e-9))
    bias = env.data.qfrc_bias[:7] / env.model.actuator_gainprm[:7, 0]
    target = np.clip(env.data.qpos[:7] + dq + bias, env.low, env.high)
    return 2 * (target - env.low) / (env.high - env.low) - 1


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


def reach(env, goal, mode, policy, viewer=None, seed=42):
    obs, info = env.reset(seed=seed, options={"goal": goal})
    if viewer:
        show_goal(viewer, env.goal)
    print("目标 (m)", env.goal)
    best = info["distance_to_goal"]
    use_ik = mode == "ik"
    while not info["is_success"]:
        if viewer and not viewer.is_running():
            return False
        if mode == "hybrid" and not use_ik and (best < 0.08 or env.steps >= 200):
            use_ik = True
            print(f"第 {env.steps} 步切换到逆运动学微调")
        action = ik_action(env) if use_ik else policy.predict(obs, deterministic=True)[0]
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
    parser.add_argument("--mode", choices=["ppo", "ik", "hybrid"], default="hybrid")
    parser.add_argument("--weights", help="PPO 权重 zip 文件路径")
    parser.add_argument("--headless", action="store_true", help="无窗口测试")
    args = parser.parse_args()
    env = PandaReachEnv()
    policy = None
    if args.mode != "ik":
        from policy import DEFAULT, load_policy
        policy = load_policy(env, args.weights or DEFAULT)
    window = nullcontext()
    if not args.headless:
        from mujoco.viewer import launch_passive
        window = launch_passive(env.model, env.data)
    with window as viewer:
        ok = reach(env, None if args.random else args.goal, args.mode, policy, viewer, args.seed)
        if viewer:
            print("仿真已暂停，关闭窗口退出。")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.04)
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
