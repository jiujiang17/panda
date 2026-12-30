"""Regression tests for the observation ablation and PPO continuation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import study
from reach_reward import GROUPS


class ObservationTest(unittest.TestCase):
    def test_same_dynamics_and_rewards(self):
        envs = [cls(max_steps=100) for cls in GROUPS.values()]
        try:
            for e,n in zip(envs,(10,13,20),strict=True):
                x,_ = e.reset(seed=10059)
                self.assertEqual(x.shape, (n,))
                self.assertTrue(e.observation_space.contains(x))
                if n == 20:
                    np.testing.assert_array_equal(x[13:], np.zeros(7))
            for action in np.random.default_rng(42).uniform(-1,1,(100,7)):
                ra,rb,rc = [e.step(action) for e in envs]
                self.assertEqual(ra[1:4], rb[1:4])
                self.assertEqual(ra[1:4], rc[1:4])
                np.testing.assert_array_equal(rb[0][:10],ra[0])
                np.testing.assert_array_equal(rc[0][:13],rb[0])
                for e in envs[1:]:
                    np.testing.assert_array_equal(e.data.ctrl,envs[0].data.ctrl)
                    np.testing.assert_array_equal(e.data.qpos,envs[0].data.qpos)
                delta = envs[1].goal-envs[1].ee.xpos
                np.testing.assert_array_equal(rb[0][10:],delta.astype(np.float32))
                np.testing.assert_array_equal(rc[0][13:],envs[2].data.qvel[:7].astype(np.float32))
            self.assertTrue(ra[3])
            for e in envs:
                e.reset(options={"goal":e.start.copy()})
                self.assertEqual(e.step(np.zeros(7))[2:4],(True,False))
        finally:
            for e in envs:
                e.close()

    def test_restore(self):
        torch.set_num_threads(1)
        for cls in GROUPS.values():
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
