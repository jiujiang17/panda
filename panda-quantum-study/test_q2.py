"""CPU smoke tests for Q2. All test archives are temporary."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from checkpoint import restore, save_model
from policy import NETWORK
from train import make_vec_env
from variants import ENVIRONMENTS, Q2Policy, build_ppo, load_policy


class Q2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = make_vec_env(ENVIRONMENTS["Q2"], n_envs=2, seed=42)
        self.addCleanup(self.env.close)

    def test_match_and_measure(self):
        self.assertIs(ENVIRONMENTS["Q2"], ENVIRONMENTS["Q1"])
        q1 = build_ppo(self.env, 42, "Q1")
        q2 = build_ppo(self.env, 42, "Q2")
        self.assertEqual(sum(p.numel() for p in q2.policy.parameters()), 38963)
        for name, param in q1.policy.named_parameters():
            if "value_net" not in name:
                self.assertTrue(torch.equal(param, q2.policy.get_parameter(name)), name)
        x = torch.as_tensor(self.env.reset())
        np.testing.assert_array_equal(q1.predict(x.numpy(), deterministic=True)[0],
                                      q2.predict(x.numpy(), deterministic=True)[0])
        c = q2.policy.mlp_extractor.value_net
        z = c(x)
        self.assertEqual(z.shape, (2,4))
        self.assertTrue(torch.isfinite(z).all() and (z.abs()<=1.00001).all())
        self.assertEqual(q2.policy.predict_values(x[:1]).shape, (1,1))
        grad = torch.autograd.grad(q2.policy.value_net(z).sum(), z)[0]
        self.assertTrue((grad.abs().sum(0)>0).all())
        self.assertEqual({id(p) for p in q2.policy.parameters()},
                         {id(p) for g in q2.policy.optimizer.param_groups for p in g["params"]})

    def test_learn_and_resume(self):
        m = PPO(Q2Policy, self.env, policy_kwargs=NETWORK, n_steps=32, n_epochs=2,
                batch_size=32, seed=42, learning_rate=2e-4, device="cpu")
        initial = {k:v.detach().clone() for k,v in m.policy.named_parameters()}
        m.learn(64, reset_num_timesteps=False)
        for name in ["mlp_extractor.value_net.weights", "mlp_extractor.value_net.input_scaling",
                     "mlp_extractor.value_net.encoder.0.weight", "mlp_extractor.value_net.encoder.2.weight",
                     "value_net.0.weight","value_net.2.weight","action_net.weight"]:
            self.assertFalse(torch.equal(initial[name], m.policy.get_parameter(name)), name)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.zip"
            save_model(m, path)
            x = m._last_obs.copy()
            actions = m.predict(x, deterministic=True)[0]
            m.learn(64, reset_num_timesteps=False)
            policy = load_policy(self.env, path, "Q2")
            np.testing.assert_array_equal(actions, policy.predict(x, deterministic=True)[0])
            saved = PPO.load(path, env=self.env, device="cpu", force_reset=True)
            restore(saved)
            saved.learn(64, reset_num_timesteps=False)
            for name, p in m.policy.named_parameters():
                torch.testing.assert_close(p,saved.policy.get_parameter(name),rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
