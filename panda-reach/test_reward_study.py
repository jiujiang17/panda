import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import reward_study as exp
from reach_env import PandaReachEnv
from reach_reward import ProgressReachEnv, distance_reward


class StudyTest(unittest.TestCase):
    def test_rewards(self):
        self.assertLess(distance_reward(.008, .008, False), 0)
        self.assertGreater(distance_reward(.009,.008,False), distance_reward(.007,.008,False))
        self.assertGreater(distance_reward(.008,.004,True), 0)
        a, b = PandaReachEnv(max_steps=2), ProgressReachEnv(max_steps=2)
        try:
            for e in [a,b]:
                e.reset(seed=42)
            self.assertFalse(b.has_other_contact())
            for step in range(2):
                ref = a.step(np.zeros(7))
                obs, reward, done, timeout, info = b.step(np.zeros(7))
                np.testing.assert_array_equal(obs, ref[0])
                self.assertEqual(info["distance_to_goal"], ref[4]["distance_to_goal"])
                self.assertFalse(done)
                self.assertEqual(timeout, step == 1)
                self.assertTrue(np.isfinite(reward))
                if timeout:
                    self.assertLess(reward, -10)
            b.reset(options={"goal":b.start})
            _, reward, done, timeout, _ = b.step(np.zeros(7))
            self.assertTrue(done and not timeout)
            self.assertGreater(reward, 0)
        finally:
            a.close()
            b.close()

    def test_saved_state(self):
        torch.set_num_threads(1)
        self.assertEqual(exp.schedule(True),[10**6*t for t in (10,20,50,100,200,400)])
        for mode in exp.ENVIRONMENTS:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                env = exp.make_vec_env(exp.ENVIRONMENTS[mode], n_envs=2, seed=42)
                try:
                    m = exp.build_ppo(env, 42, 0)
                    m.learn(1024, reset_num_timesteps=False)
                    path = Path(tmp) / "test.zip"
                    exp.save_model(m, path)
                    m.learn(2048, reset_num_timesteps=False)
                    copy = exp.sb3.PPO.load(path, env=env, device="cpu",force_reset=True)
                    exp.restore(copy)
                    copy.learn(2048,reset_num_timesteps=False)
                    self.assertEqual(copy.num_timesteps,3072)
                    for a,b in zip(m.policy.parameters(),copy.policy.parameters(),strict=True):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                finally:
                    env.close()

    def test_pause(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp,'schedule',return_value=[1024,2048]), patch.object(exp,'evaluate_stage'):
            folder = Path(tmp)/"progress"
            exp.train_one(folder,"progress",42,2,True,False,1024)
            self.assertTrue((folder/"step_1024.zip").exists())
            self.assertFalse((folder/"step_2048.zip").exists())
            exp.train_one(folder,"progress",42,2,True,True)
            self.assertTrue((folder/"step_2048.zip").exists())


if __name__ == "__main__":
    unittest.main()
