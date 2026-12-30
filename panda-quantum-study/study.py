"""Q2 / Q1 / B. The default pilot is 16 complete rollouts. --steps is a cumulative target."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import torch
from stable_baselines3 import PPO

from checkpoint import restore, save_model
from evaluate import evaluate, summary
from reach_env import ROOT
from train import make_vec_env
from variants import ENVIRONMENTS, build_ppo


def saved_steps(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("data"))["num_timesteps"]


def train(folder, mode, steps, seed, full, resume):
    folder.mkdir(parents=True, exist_ok=resume)
    inputs = ["train.py", "policy.py", "reach_env.py", "reach_reward.py", "quantum_layer.py",
              "third_party/cleanqrl/circuit.py", "model/panda.xml", "model/scene.xml", "uv.lock"]
    if mode == "Q2":
        inputs += ["variants.py", "study.py", "checkpoint.py"]
    cfg = dict(group=mode, seed=seed, full=full, envs=4, observation_dim=13,
               sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in inputs})
    meta = folder / "config.json"
    if resume and (not meta.exists() or json.loads(meta.read_text()) != cfg):
        raise ValueError("Configuration mismatch. Use a new --out folder.")
    env = make_vec_env(ENVIRONMENTS[mode], n_envs=cfg["envs"], seed=seed)
    try:
        if resume:
            paths = [*folder.glob("step_*.zip"), *folder.glob("latest.zip")]
            if not paths:
                raise FileNotFoundError("No saved checkpoints")
            path = max(paths, key=saved_steps)
            model = PPO.load(path, env=env, device="cpu", force_reset=True)
            restore(model)
            print("Resume", path, model.num_timesteps, flush=True)
        else:
            model = build_ppo(env, seed, mode)
            meta.write_text(json.dumps(cfg, indent=2))
        dest = folder / f"step_{steps}.zip"
        if model.num_timesteps >= steps and not dest.exists():
            raise ValueError("--steps must exceed the current number of steps")
        print(mode, "parameters", sum(p.numel() for p in model.policy.parameters()), flush=True)
        start = model.num_timesteps
        t0 = time.perf_counter()
        critic = model.policy.mlp_extractor.value_net
        while model.num_timesteps < steps:
            if mode in ("Q1", "Q2"):
                before = critic.weights.detach().clone()
            chunk = min(32768, steps - model.num_timesteps)
            if mode == "Q2" and start == model.num_timesteps:
                chunk = min(chunk, 2048)
            model.learn(chunk, reset_num_timesteps=False,
                        log_interval=None, progress_bar=False)
            elapsed = time.perf_counter() - t0
            actual = model.num_timesteps
            if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
                raise FloatingPointError("Non-finite parameters")
            extra = ""
            if mode in ("Q1", "Q2"):
                change = (critic.weights.detach() - before).norm().item()
                if not change > 0:
                    raise RuntimeError("Quantum weights did not update")
                extra = f"circuit_delta_L2={change:.7g}"
            print(mode, f"steps={actual} elapsed={elapsed:.2f}s fps={(actual-start)/elapsed:.1f}",
                  f"epochs={model._n_updates}", extra, flush=True)
            save_model(model, dest if actual >= steps else folder / "latest.zip")
    finally:
        env.close()
    evaluate(folder.parent, mode, steps, full)
    summary(folder.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=ENVIRONMENTS, default="Q1")
    p.add_argument("--steps", type=int, default=32768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--full", action="store_true", help="Use 100 formal evaluation goals instead of 32 pilot goals")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.steps <= 0:
        p.error("--steps must be positive")
    root = a.out or ROOT / "checkpoints" / ("formal" if a.full else "pilot")
    for group in ENVIRONMENTS:
        cfg = root / group / "config.json"
        if cfg.is_file() and json.loads(cfg.read_text())["full"] != a.full:
            p.error("Do not mix pilot and formal goals in one directory")
    torch.set_num_threads(1)
    train(root / a.group, a.group, a.steps, a.seed, a.full, a.resume)
