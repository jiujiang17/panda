"""Panda 末端到点任务，改编自 rl_panda_reach_target_high_profile.py。"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
HOME = np.array([0, -np.pi/4, 0, -3*np.pi/4, 0, np.pi/2, np.pi/4])


class PandaReachEnv(gym.Env):
    threshold = 0.005  # 米

    def __init__(self, max_steps=1500):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.ee = self.data.body("ee_center_body")
        self.low, self.high = self.model.jnt_range[:7].T
        self.max_steps = max_steps
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (10,), np.float32)

    def _random_goal(self):
        # 原项目的均匀采样区域与距离限制，直接收紧 x、z 的下界。
        while True:
            goal = self.np_random.uniform([0.2, -0.5, 0.2], [0.8, 0.5, 0.3])
            if 0.4 < np.linalg.norm(goal - self.start) < 0.5:
                return goal

    def _obs(self):
        return np.concatenate((self.data.qpos[:7], self.goal)).astype(np.float32)

    def _info(self):
        distance = float(np.linalg.norm(self.ee.xpos - self.goal))
        return dict(distance_to_goal=distance, is_success=distance < self.threshold,
                    collision=self.data.ncon > 0, ee_pos=self.ee.xpos.copy())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = HOME
        self.data.ctrl[:7] = HOME
        mujoco.mj_forward(self.model, self.data)
        self.start = self.ee.xpos.copy()
        goal = (options or {}).get("goal")
        self.goal = self._random_goal() if goal is None else np.array(goal, dtype=float)
        if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
            raise ValueError("目标必须是三个有限数值 x y z，单位为米")
        self.prev_action = np.zeros(7)
        self.min_error = np.inf
        self.steps = 0
        return self._obs(), self._info()

    def _reward(self, distance, action):
        # 保留原来的分段距离奖励和直线路径奖励。
        if distance < self.threshold:
            proximity = 100
        elif distance < 2 * self.threshold:
            proximity = 50
        elif distance < 3 * self.threshold:
            proximity = 10
        else:
            proximity = 1 / (1 + distance)

        line = self.goal - self.start
        t = np.clip((self.ee.xpos - self.start) @ line / max(line @ line, 1e-12), 0, 1)
        error = np.linalg.norm(self.ee.xpos - (self.start + t * line))
        self.min_error = min(self.min_error, error)
        straight = 3 / (1 + error) - (error - self.min_error)

        # 末端局部 Z 轴和世界向下方向的夹角。
        tilt = np.arccos(np.clip(-self.ee.xmat[8], -1, 1))
        smooth = np.linalg.norm(action - self.prev_action)
        q = self.data.qpos[:7]
        excess = np.abs(q - np.clip(q, self.low, self.high)).sum()
        return float(proximity + straight - self.data.ncon - 0.1*smooth
                     - 0.3*tilt - 0.5*excess)

    def target_angles(self, action):
        return self.low + (action + 1) * (self.high - self.low) / 2

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("动作必须包含 7 个有限数值")
        self.data.ctrl[:7] = self.target_angles(action)
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)  # 让末端坐标与积分后的关节角同步
        self.steps += 1
        info = self._info()
        reward = self._reward(info["distance_to_goal"], action)
        self.prev_action = action.copy()
        done = info["is_success"]
        timeout = self.steps >= self.max_steps and not done
        return self._obs(), reward - 10 * timeout, done, timeout, info
