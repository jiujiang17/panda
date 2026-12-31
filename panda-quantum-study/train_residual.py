"""Train R or Q3 on the B environment. --steps is the cumulative goal."""
import argparse
import csv
import hashlib
import json
import logging
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from checkpoint import restore, save_model
from evaluate import evaluate_checkpoint
from reach_env import ROOT
from reach_reward import RelativeReachEnv
from residual_policy import ALPHA, POLICIES, build_ppo, load_policy
from study import saved_steps
from train import make_vec_env

MILLION = 1_000_000
PER_SAVE = 32_768
SOURCES = ("train_residual.py", "residual_policy.py", "checkpoint.py", "evaluate.py",
           "reach_env.py", "reach_reward.py", "policy.py", "train.py",
           "third_party/cleanqrl/circuit.py", "model/panda.xml", "model/scene.xml", "uv.lock")


def milestones(steps):
    return [*range(MILLION, steps, MILLION), steps]


def configuration(group, seed, pilot):
    return dict(group=group, seed=seed, pilot=pilot, alpha=ALPHA, envs=4, control="absolute",
                observation_dim=13, feedback=False, test_start=20000 if pilot else 10000,
                test_count=32 if pilot else 100,
                sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in SOURCES})


def assess(folder, cfg, target):
    # Load a frozen actor in a separate environment without disturbing training.
    with torch.random.fork_rng(devices=[]):
        evaluate_checkpoint(folder, cfg["group"], target, not cfg["pilot"],
                            RelativeReachEnv, load_policy)
    with (folder / f"eval_{target}.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    start = cfg["test_start"]
    if [int(r["seed"]) for r in rows] != list(range(start, start + cfg["test_count"])):
        raise ValueError("Unexpected evaluation seeds")
    logging.info("target=%d hits=%d/%d median_min_mm=%.3f mean_saturation=%.3f",
                 target, sum(int(r["success"]) for r in rows), len(rows),
                 np.median([float(r["min_mm"]) for r in rows]),
                 np.mean([float(r["saturated_fraction"]) for r in rows]))


def progress(model, start, t0):
    metrics = model.logger.name_to_value
    with torch.no_grad():
        x = model.rollout_buffer.observations.reshape(-1, 13)
        correction = ALPHA * model.policy.residual(torch.from_numpy(x[:256]))
    logging.info("steps=%d fps=%.1f epochs=%d actor_loss=%.6g critic_loss=%.6g "
                 "explained_variance=%.5g mean_abs_correction=%.6g",
                 model.num_timesteps, (model.num_timesteps - start) / (time.monotonic() - t0),
                 model._n_updates, metrics["train/policy_gradient_loss"], metrics["train/value_loss"],
                 metrics["train/explained_variance"], correction.abs().mean().item())


def train(folder, cfg, steps, resume):
    group, seed = cfg["group"], cfg["seed"]
    meta = folder / "config.json"
    if resume:
        if not meta.is_file() or json.loads(meta.read_text()) != cfg:
            raise ValueError("Missing run or changed sources/configuration. Check the code version.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        meta.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    env = make_vec_env(RelativeReachEnv, n_envs=cfg["envs"], seed=seed)
    try:
        latest = folder / "latest.zip"
        if resume:
            files = [*folder.glob("step_*.zip"), *folder.glob("latest.zip")]
            if not files:
                raise FileNotFoundError("No checkpoint to resume")
            path = max(files, key=saved_steps)
            model = PPO.load(path, env=env, device="cpu", force_reset=True)
            if model.policy.group != group or model.seed != seed:
                raise ValueError("Checkpoint group or seed mismatch")
            restore(model)
            logging.info("Resumed %s at %d steps", path.name, model.num_timesteps)
        else:
            model = build_ppo(env, seed, group)
        logging.info("group=%s seed=%d parameters=%d target=%d pilot=%s", group, seed,
                     sum(p.numel() for p in model.policy.parameters()), steps, cfg["pilot"])
        for target in milestones(steps):
            dest = folder / f"step_{target}.zip"
            if not dest.exists():
                if model.num_timesteps >= target + model.n_steps * model.n_envs:
                    raise ValueError(f"Cannot recreate past milestone {target} from a later model")
                start, t0 = model.num_timesteps, time.monotonic()
                while model.num_timesteps < target:
                    # Give immediate feedback and a recovery point after rollout one.
                    period = model.n_steps * model.n_envs if not model.num_timesteps else PER_SAVE
                    chunk = min(period, target - model.num_timesteps)
                    model.learn(chunk, reset_num_timesteps=False, log_interval=None)
                    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
                        raise FloatingPointError("Non-finite network parameters")
                    progress(model, start, t0)
                    if model.num_timesteps < target:
                        save_model(model, latest)
                save_model(model, dest)
            if not (target <= saved_steps(dest) < target + model.n_steps * model.n_envs):
                raise ValueError(f"Unexpected step count in {dest.name}")
            if not (folder / f"eval_{target}.csv").exists():
                assess(folder, cfg, target)
        logging.info("Training and evaluation complete at %d steps", model.num_timesteps)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=POLICIES, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, help="Cumulative target. Required unless --pilot.")
    p.add_argument("--pilot", action="store_true", help="Separate short run, default 32,768 steps")
    p.add_argument("--resume", action="store_true", help="Continue this group, seed and run type")
    args = p.parse_args()
    if args.steps is None and args.pilot:
        args.steps = PER_SAVE
    if not args.steps or args.steps < 0 or args.seed < 0:
        p.error("Provide --steps > 0 or --pilot, with a nonnegative seed.")
    label = ("pilot_" if args.pilot else "") + f"seed_{args.seed}"
    folder = ROOT / "checkpoints" / args.group / label
    if folder.exists() and not args.resume:
        p.error(f"{folder} already exists. Use --resume only after the previous run has stopped.")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    logfile = logs / f"{args.group}_{label}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(logfile, encoding="utf-8")])
    torch.set_num_threads(1)
    try:
        train(folder, configuration(args.group, args.seed, args.pilot), args.steps, args.resume)
    except Exception:
        logging.exception("Training or evaluation interrupted")
        raise


if __name__ == "__main__":
    main()
