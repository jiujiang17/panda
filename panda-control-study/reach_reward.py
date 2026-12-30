"""候选奖励。沿用原任务的观测、控制、5 mm 成功判定、1500 步超时及超时扣分。"""
import math

import numpy as np

from reach_env import PandaReachEnv


def distance_reward(previous, distance, success):
    """单位为米。靠近得分，停留扣分，成功只在回合终止步奖励。"""
    progress = 40.0 * (previous - distance)
    cost = distance + 0.2 * distance / (distance + 0.02) + 0.01
    return progress - cost + 20.0 * success


class ProgressReachEnv(PandaReachEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fingers = {self.model.body(name).id for name in ("left_finger", "right_finger")}

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.previous_distance = info["distance_to_goal"]
        self.previous_position = self.start.copy()
        return obs, info

    def has_other_contact(self):
        # 夹爪闭合时，左右手指间一次接触可产生多个接触点。
        if not self.data.ncon:
            return False
        bodies = self.model.geom_bodyid
        return any({bodies[g1], bodies[g2]} != self.fingers for g1, g2 in self.data.contact.geom)

    def _reward(self, distance, action):
        reward = distance_reward(self.previous_distance, distance, distance < self.threshold)
        # 用末端实际位移估计速度，越接近目标，越重视减速。
        p = self.ee.xpos
        length = math.dist(p, self.previous_position)
        speed = length / self.model.opt.timestep
        near = max(0.0, 1.0 - distance / 0.08)
        reward -= 3.0 * length + 0.08 * near * min(speed, 3.0)
        reward -= 0.01 * math.dist(action, self.prev_action)
        reward -= 0.02 * math.acos(max(-1.0, min(1.0, -self.ee.xmat[8])))
        q = self.data.qpos[:7]
        reward -= 0.5 * np.abs(q - np.clip(q, self.low, self.high)).sum()
        reward -= 0.5 * self.has_other_contact()
        self.previous_distance = distance
        self.previous_position = p.copy()
        return float(reward)


class DeltaReachEnv(ProgressReachEnv):
    """相对于当前实测角的目标偏移。每步重新计算，不累积上一步指令。"""
    offset_rad = 0.10

    def target_angles(self, action):
        return np.clip(self.data.qpos[:7] + self.offset_rad * action, self.low, self.high)


CONTROLS = {"absolute": ProgressReachEnv, "delta": DeltaReachEnv}
