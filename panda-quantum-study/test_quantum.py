"""Fast CPU checks for the B -> Q1 transplant. No production checkpoint writes."""
import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from stable_baselines3 import PPO

from checkpoint import restore, save_model
from policy import QuantumPolicy, NETWORK, load_policy
from reach_env import ROOT
from train import ENVIRONMENTS, make_vec_env, build_ppo


def function(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name == "parameterized_quantum_circuit"))


class QuantumTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = make_vec_env(ENVIRONMENTS["Q1"], n_envs=2, seed=42)
        self.addCleanup(self.env.close)

    def test_upstream_and_actor(self):
        src = ROOT / "third_party" / "cleanqrl"
        self.assertEqual(function(src / "circuit.py"), function(src / "ppo_quantum_continuous_action.py"))
        self.assertIs(ENVIRONMENTS["B"], ENVIRONMENTS["Q1"])
        b = build_ppo(self.env, 42, "B").policy
        q = build_ppo(self.env, 42, "Q1").policy
        x = torch.as_tensor(self.env.reset())
        for name, p in b.named_parameters():
            if "value_net" not in name:
                self.assertTrue(torch.equal(p, q.get_parameter(name)), name)
        np.testing.assert_array_equal(b.predict(x.numpy(), deterministic=True)[0],
                                      q.predict(x.numpy(), deterministic=True)[0])
        self.assertEqual(q.predict_values(x[:1]).shape, (1, 1))
        v = q.predict_values(x)
        self.assertEqual(v.shape, (2, 1))
        v.sum().backward()
        for name, p in q.mlp_extractor.value_net.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, name)
        self.assertEqual({id(p) for p in q.parameters()},
                         {id(p) for group in q.optimizer.param_groups for p in group["params"]})

    def test_update_reload_and_continue(self):
        m = PPO(QuantumPolicy, self.env, policy_kwargs=NETWORK, n_steps=32, n_epochs=2,
                batch_size=32, seed=42, learning_rate=2e-4, device="cpu")
        initial = {n: p.detach().clone() for n,p in m.policy.named_parameters()}
        m.learn(64, reset_num_timesteps=False)
        for name in ["mlp_extractor.value_net.weights", "mlp_extractor.value_net.input_scaling",
                     "mlp_extractor.value_net.encoder.weight", "action_net.weight"]:
            self.assertFalse(torch.equal(initial[name], m.policy.get_parameter(name)), name)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.zip"
            save_model(m, path)
            x = m._last_obs.copy()
            actions = m.predict(x, deterministic=True)[0]
            self.assertEqual(actions.shape, (2, 7))
            m.learn(64, reset_num_timesteps=False)
            p = load_policy(self.env, path)
            np.testing.assert_array_equal(actions, p.predict(x, deterministic=True)[0])
            reloaded = PPO.load(path, env=self.env, device="cpu", force_reset=True)
            restore(reloaded)
            reloaded.learn(64, reset_num_timesteps=False)
            self.assertEqual(reloaded.num_timesteps, 128)
            for name, p in m.policy.named_parameters():
                torch.testing.assert_close(p, reloaded.policy.get_parameter(name), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
