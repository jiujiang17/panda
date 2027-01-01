"""Time R and Q3 on CPU or one CUDA device. Benchmark files are not resumable runs."""
import argparse
import logging
import platform
from time import perf_counter

import gymnasium
import mujoco
import numpy as np
import pennylane as qml
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from reach_env import ROOT
from reach_reward import RelativeReachEnv
from residual_policy import NETWORK, POLICIES, FourZCore
from third_party.cleanqrl.circuit import parameterized_quantum_circuit


def prepare_cuda_core(core):
    # PennyLane 0.45.1 otherwise creates the all-zero state on CPU.
    zero = torch.zeros(16, dtype=torch.complex128, device=core.weights.device)
    zero[0] = 1

    def circuit(*args):
        qml.StatePrep(zero, wires=range(4), validate_norm=False)
        return parameterized_quantum_circuit(*args)

    core.circuit = qml.QNode(circuit, qml.device("default.qubit", wires=4, seed=0),
                             interface="torch", diff_method="backprop")
    with torch.random.fork_rng(devices=[]):
        reference = FourZCore()
        reference.load_state_dict(core.state_dict())
        for batch in (4, 256):
            x = torch.randn(batch, 4, requires_grad=True)
            z = x.detach().to(core.weights.device).requires_grad_()
            y, v = reference(x), core(z)
            torch.testing.assert_close(v.cpu(), y, atol=1e-5, rtol=1e-5)
            expected = torch.autograd.grad(y.mean(), (x, *reference.parameters()))
            actual = torch.autograd.grad(v.mean(), (z, *core.parameters()))
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a.cpu(), b, atol=1e-6, rtol=1e-5)
            logging.info("CPU/CUDA core output and gradient check passed batch=%d", batch)



class Timer(BaseCallback):
    def now(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        return perf_counter()

    def _on_rollout_start(self):
        self.start = self.now()

    def _on_rollout_end(self):
        self.rollout = self.now() - self.start

    def _on_step(self):
        return True


def benchmark(group, device, folder):
    env = make_vec_env(RelativeReachEnv, n_envs=4, seed=42)
    try:
        model = sb3.PPO(POLICIES[group], env, policy_kwargs=NETWORK, n_steps=512,
                        batch_size=256, n_epochs=10, gamma=0.99, learning_rate=2e-4,
                        device="cuda:0" if device == "cuda" else "cpu", seed=42, verbose=0)
        if model.device.type != device or any(p.device != model.device for p in model.policy.parameters()):
            raise RuntimeError("Policy did not use the requested device")
        if group == "Q3" and device == "cuda":
            prepare_cuda_core(model.policy.residual.core)
        timer = Timer()
        times = []
        for i in range(16):
            start = perf_counter()
            model.learn(2048, reset_num_timesteps=False, callback=timer, log_interval=None)
            elapsed = timer.now() - start
            times.append((elapsed, timer.rollout))
            if i == 0:
                with torch.no_grad():
                    y = model.policy.residual.core(torch.zeros(4, 4, device=model.device))
                if y.device != model.device:
                    raise RuntimeError("Residual core returned output on the wrong device")
                logging.info("%s policy=%s core_output=%s", group, model.device, y.device)
            logging.info("%s steps=%d rollout_s=%.4f other_s=%.4f fps=%.2f",
                         group, model.num_timesteps, timer.rollout, elapsed - timer.rollout, 2048/elapsed)
        if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
            raise FloatingPointError("Non-finite parameters")
        total, rollout = np.sum(times, axis=0)
        logging.info("%s steps=%d updates=%d total_s=%.4f rollout_s=%.4f other_s=%.4f "
                     "fps=%.2f warm_fps=%.2f", group, model.num_timesteps, model._n_updates,
                     total, rollout, total-rollout, 32768/total, 30720/(total-times[0][0]))
        model.save(folder / f"{group}_32768.zip")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--label", required=True)
    parser.add_argument("--group", choices=POLICIES)
    args = parser.parse_args()
    if not args.label.isidentifier():
        parser.error("Use an identifier for --label")
    name = f"{args.label}_{args.device}"
    folder = ROOT / "checkpoints" / "benchmark" / name
    folder.mkdir(parents=True, exist_ok=False)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs" / f"benchmark_{name}.log", mode="x")])
    torch.set_num_threads(1)
    logging.info("python=%s torch=%s sb3=%s numpy=%s mujoco=%s pennylane=%s gymnasium=%s device=%s",
                 platform.python_version(), torch.__version__, sb3.__version__, np.__version__,
                 mujoco.__version__, qml.__version__, gymnasium.__version__,
                 torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
    for group in ([args.group] if args.group else POLICIES):
        benchmark(group, args.device, folder)


if __name__ == "__main__":
    main()
