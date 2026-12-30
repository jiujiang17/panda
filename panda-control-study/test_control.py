"""Control mapping and resume tests for the paired experiment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import reward_study as study
from reach_reward import CONTROLS, DeltaReachEnv, ProgressReachEnv


class ControlTest(unittest.TestCase):
    def test_mapping_and_reward(self):
        absolute, delta = ProgressReachEnv(), DeltaReachEnv()
        try:
            rng = np.random.default_rng(42)
            for seed in (10000, 10059, 10099):
                obs, _ = absolute.reset(seed=seed)
                np.testing.assert_array_equal(obs, delta.reset(seed=seed)[0])
                self.assertIs(type(absolute)._reward, type(delta)._reward)
                for action in rng.uniform(-2, 2, (20, 7)):
                    q = delta.data.qpos[:7].copy()
                    a = np.clip(action, -1, 1)
                    obs, r, _, _, _ = delta.step(action)
                    expected = np.clip(q + a * 0.1, delta.low, delta.high)
                    np.testing.assert_allclose(delta.data.ctrl[:7], expected)
                    np.testing.assert_array_equal(delta.prev_action, a)
                    self.assertTrue(np.isfinite(r))
                    self.assertEqual(obs.shape, (10,))
                    absolute.step(action)
                    ref = absolute.low + (a + 1)*(absolute.high - absolute.low)/2
                    np.testing.assert_allclose(absolute.data.ctrl[:7], ref)
            for limit, sign in ((delta.low, -1), (delta.high, 1)):
                delta.data.qpos[:7] = limit
                np.testing.assert_array_equal(delta.target_angles(sign * np.ones(7)), limit)
        finally:
            absolute.close()
            delta.close()

    def test_episode(self):
        for cls in CONTROLS.values():
            env = cls(max_steps=2)
            try:
                env.reset(seed=42)
                self.assertEqual(env.step(np.zeros(7))[2:4], (False, False))
                self.assertEqual(env.step(np.zeros(7))[2:4], (False, True))
                env.reset(options={"goal": env.start.copy()})
                self.assertEqual(env.step(np.zeros(7))[2:4], (True, False))
            finally:
                env.close()

    def test_restore(self):
        torch.set_num_threads(1)
        for cls in CONTROLS.values():
            with tempfile.TemporaryDirectory() as tmp:
                env = study.make_vec_env(cls, n_envs=2, seed=42)
                try:
                    m = study.build_ppo(env, 42, 0)
                    m.learn(1024, reset_num_timesteps=False)
                    path = Path(tmp) / "test.zip"
                    study.save_model(m, path)
                    m.learn(2048, reset_num_timesteps=False)
                    saved = study.sb3.PPO.load(path, env=env, device="cpu", force_reset=True)
                    study.restore(saved)
                    saved.learn(2048, reset_num_timesteps=False)
                    self.assertEqual(saved.num_timesteps, m.num_timesteps)
                    for a,b in zip(m.policy.parameters(),saved.policy.parameters(),strict=True):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
