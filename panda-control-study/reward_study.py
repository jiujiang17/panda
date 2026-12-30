"""Paired PPO control runs. The default is a short CPU pilot, never a long run."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import stable_baselines3 as sb3
import mujoco
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from evaluate_rewards import evaluate
from train import ENVIRONMENTS, ROOT, build_ppo, make_vec_env

MILESTONES = (1, 5, 10, 20, 50, 100, 200, 400)


class TrainingLog(BaseCallback):
    """Print progress after completed PPO updates without changing the rollout."""
    def _on_training_start(self):
        self.start = self.last = self.model.num_timesteps
        self.t0 = time.perf_counter()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        step = self.model.num_timesteps
        if step == self.start or (self.last != self.start and step - self.last < 100_000):
            return
        self.last = step
        fps = (step - self.start) / (time.perf_counter() - self.t0)
        print(datetime.now().isoformat(timespec="seconds"), f"steps={step} fps={fps:.1f}",
              f"epochs={self.model._n_updates}", flush=True)


def schedule(full):
    return [m * 1_000_000 for m in MILESTONES] if full else [32768, 131072]


def evaluate_stage(folder, mode, target, full):
    # Loading a policy initializes temporary random weights. Isolate that RNG use.
    with torch.random.fork_rng(devices=[]):
        evaluate(folder.parent, mode, target, full)
    # 汇总在两组均结束后由 evaluate_rewards.py 执行，避免并行写入。


def capture(model):
    """Capture training state at an update boundary, with no partial rollout."""
    snapshots = []
    for wrapped in model.env.envs:
        e = wrapped.unwrapped
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(e.model, spec))
        mujoco.mj_getState(e.model, e.data, state, spec)
        snapshots.append(dict(state=state, rng=e.np_random.bit_generator.state,
                              goal=e.goal, start=e.start, steps=e.steps,
                              last=e.prev_action, minimum=e.min_error,
                              rewards=wrapped.rewards.copy()))
    return snapshots, np.random.get_state(), torch.get_rng_state()


def restore(model):
    snapshots, numpy_rng, torch_rng = model.study_state
    model.env.reset()
    for wrapped, snap in zip(model.env.envs, snapshots, strict=True):
        e = wrapped.unwrapped
        mujoco.mj_setState(e.model, e.data, snap["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(e.model, e.data)
        # Preserve the saved solver warm start, which mj_forward can modify.
        mujoco.mj_setState(e.model, e.data, snap["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        e.np_random.bit_generator.state = snap["rng"]
        e.goal, e.start, e.steps = snap["goal"], snap["start"], snap["steps"]
        e.prev_action, e.min_error = snap["last"], snap["minimum"]
        if hasattr(e, "previous_position"):
            e.previous_position = e.ee.xpos.copy()
            e.previous_distance = e._info()["distance_to_goal"]
        wrapped.rewards = snap["rewards"].copy()
    model._last_obs = np.stack([w.unwrapped._obs() for w in model.env.envs])
    np.random.set_state(numpy_rng)
    torch.set_rng_state(torch_rng)


def save_model(model, path):
    model.study_state = capture(model)
    tmp = path.with_suffix(".partial.zip")
    model.save(tmp)
    tmp.replace(path)


def train_one(folder, mode, seed, n, full, resume, until=None):
    folder.mkdir(parents=True, exist_ok=resume)
    meta = folder / "config.json"
    targets = schedule(full)
    source = hashlib.sha256()
    for name in ("reach_env.py", "reach_reward.py", "train.py", "policy.py", "model/panda.xml",
                 "model/scene.xml"):
        source.update((ROOT / name).read_bytes())
    cfg = dict(reward="progress", control=mode, offset_rad=getattr(ENVIRONMENTS[mode], "offset_rad", None),
                seed=seed, envs=n, targets=targets, sb3=sb3.__version__,
               torch=str(torch.__version__), numpy=np.__version__, mujoco=mujoco.__version__,
               source=source.hexdigest())
    latest = folder / "latest.zip"
    env = make_vec_env(ENVIRONMENTS[mode], n_envs=n, seed=seed)
    try:
        if resume and meta.exists():
            if json.loads(meta.read_text()) != cfg:
                raise ValueError("Training settings or sources changed. Use a new run directory.")
            saves = [folder / f"step_{t}.zip" for t in targets if (folder / f"step_{t}.zip").exists()]
            if latest.exists():
                saves.append(latest)
            if saves:
                # Only resume trusted checkpoints created by this experiment.
                from zipfile import ZipFile
                def saved_steps(file):
                    with ZipFile(file) as z:
                        return json.loads(z.read("data"))["num_timesteps"]
                path = max(saves, key=saved_steps)
                model = sb3.PPO.load(path, env=env, device="cpu", force_reset=True)
                if hasattr(model, "study_state"):
                    restore(model)
                elif full:
                    raise ValueError("Full checkpoint missing training state")
                print("Resume:", path, model.num_timesteps, flush=True)
            else:
                model = build_ppo(env, seed, 0)
        else:
            model = build_ppo(env, seed, 0)
            meta.write_text(json.dumps(cfg, indent=2))
        if model.num_timesteps == 0:
            digest = hashlib.sha256()
            for x in model.policy.parameters():
                digest.update(x.detach().numpy().tobytes())
            (folder / "initial.sha256").write_text(digest.hexdigest())
        for target in targets:
            if until is not None and target > until:
                break
            dest = folder / f"step_{target}.zip"
            if dest.exists():
                evaluate_stage(folder, mode, target, full)
                continue
            if model.num_timesteps >= target + model.n_steps * n:
                raise ValueError(f"Missing earlier checkpoint: {dest}")
            while model.num_timesteps < target:
                start = model.num_timesteps
                t0 = time.perf_counter()
                model.learn(min(1_000_000, target - start), reset_num_timesteps=False,
                            callback=TrainingLog(),
                            log_interval=None, progress_bar=False)
                elapsed = time.perf_counter() - t0
                end = model.num_timesteps
                is_target = end >= target
                save_model(model, dest if is_target else latest)
                with (folder / "timing.csv").open("a", newline="") as out:
                    writer = csv.writer(out)
                    if out.tell() == 0:
                        writer.writerow(["start", "end", "seconds", "fps", "target"])
                    writer.writerow([start, end, elapsed, (end-start)/elapsed, target])
                print(mode, end, "steps", round((end-start)/elapsed), "steps/s", flush=True)
            if not dest.exists():
                save_model(model, dest)
            evaluate_stage(folder, mode, target, full)
        # A completed run needs only its permanent milestones.
        if latest.exists() and all((folder / f"step_{t}.zip").exists() for t in targets):
            latest.unlink()
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="Formal goals, default stop at 1M")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", choices=MILESTONES, type=int,
                   help="Pause each full training run after this many million steps")
    p.add_argument("--control", choices=["both", *ENVIRONMENTS], default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.until is not None and not args.full:
        p.error("--until requires --full")
    if args.envs < 1:
        p.error("envs must be positive")
    root = args.out or ROOT / "checkpoints" / ("control_full" if args.full else "control_pilot")
    modes = list(ENVIRONMENTS) if args.control == "both" else [args.control]
    for mode in ENVIRONMENTS:
        meta = root / mode / "config.json"
        if meta.exists():
            cfg = json.loads(meta.read_text())
            if (cfg["seed"], cfg["envs"], cfg["targets"]) != (args.seed, args.envs, schedule(args.full)):
                p.error("Incompatible seed, environment count or milestones. Use a new --out.")
    if not args.resume and any((root / mode).exists() for mode in modes):
        p.error("Output already exists. Use --resume or a new --out.")
    torch.set_num_threads(1)
    for mode in modes:
        train_one(root / mode, mode, args.seed, args.envs, args.full, args.resume,
                  (args.until or 1) * 1_000_000 if args.full else None)


if __name__ == "__main__":
    main()
