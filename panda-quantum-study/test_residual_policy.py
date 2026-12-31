"""Small CPU tests of the matched R/Q3 policies and resumable PPO updates."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import train
from checkpoint import restore, save_model
from policy import NETWORK
from residual_policy import ALPHA, POLICIES, build_ppo, load_policy


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = train.make_vec_env(train.RelativeReachEnv, n_envs=2, seed=42)
        self.addCleanup(self.env.close)

    @torch.no_grad()
    def test_matched_start_and_ppo_value_paths(self):
        baseline = train.build_ppo(self.env, 42, "B").policy
        rng = torch.get_rng_state()
        np_rng = np.random.get_state()
        obs = torch.as_tensor(self.env.reset())
        actions, values, logp = baseline(obs, deterministic=True)
        branches = []
        self.assertEqual(ALPHA, 0.1)
        for group in ("R", "Q3"):
            with self.subTest(group=group):
                policy = build_ppo(self.env, 42, group).policy
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                np.testing.assert_equal(np.random.get_state(), np_rng)
                for name, param in baseline.named_parameters():
                    self.assertTrue(torch.equal(param, policy.get_parameter(name)), name)
                branch = policy.residual
                branches.append(branch)
                self.assertEqual(sum(p.numel() for p in policy.parameters()), 75572)
                self.assertEqual(sum(p.numel() for p in branch.core.parameters()), 32)
                self.assertEqual({id(p) for p in policy.parameters()},
                                 {id(p) for g in policy.optimizer.param_groups for p in g["params"]})
                self.assertTrue(torch.equal(policy.predict_values(obs), values))
                self.assertTrue(torch.equal(branch(obs), torch.zeros_like(values)))
                for param in branch.readout[-1].parameters():
                    self.assertEqual(torch.count_nonzero(param).item(), 0)

                # A constant nonzero correction makes a missing value path visible.
                branch.readout[-1].bias.fill_(2.)
                a, v, lp = policy(obs, deterministic=True)
                ev, elp, _ = policy.evaluate_actions(obs, a)
                for output in (v, ev, policy.predict_values(obs)):
                    torch.testing.assert_close(output, values + 2 * ALPHA)
                self.assertTrue(torch.equal(a, actions))
                self.assertTrue(torch.equal(lp, logp) and torch.equal(elp, logp))
        for part in ("encoder", "readout"):
            torch.testing.assert_close(getattr(branches[0], part).state_dict(),
                                       getattr(branches[1], part).state_dict(), rtol=0, atol=0)

    def test_updates_and_exact_resume(self):
        for group in ("R", "Q3"):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as tmp:
                model = PPO(POLICIES[group], self.env, policy_kwargs=NETWORK, n_steps=32,
                            n_epochs=2, batch_size=32, seed=42, learning_rate=2e-4, device="cpu")
                before = {k: p.detach().clone() for k, p in model.policy.named_parameters()}
                model.learn(64, reset_num_timesteps=False)
                for name, p in model.policy.named_parameters():
                    if name.startswith("residual.") or name in ("value_net.weight", "action_net.weight"):
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                        self.assertFalse(torch.equal(before[name], p), name)

                path = Path(tmp) / "step_64.zip"
                save_model(model, path)
                np_rng = np.random.get_state()
                rng = torch.get_rng_state()
                loaded = load_policy(self.env, path, group)
                np.testing.assert_equal(np.random.get_state(), np_rng)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                torch.testing.assert_close(model.policy.state_dict(), loaded.state_dict(),
                                           rtol=0, atol=0)
                model.learn(64, reset_num_timesteps=False)
                resumed = PPO.load(path, env=self.env, device="cpu", force_reset=True)
                restore(resumed)
                resumed.learn(64, reset_num_timesteps=False)
                torch.testing.assert_close(model.policy.state_dict(), resumed.policy.state_dict(),
                                           rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
