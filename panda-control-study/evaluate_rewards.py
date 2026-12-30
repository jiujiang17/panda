"""Evaluate frozen PPO policies on identical goals. Never use hybrid/IK."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from policy import load_policy
from reach_reward import CONTROLS


def write_csv(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def evaluate(root, mode, target, full, env=None):
    folder = root / mode
    path = folder / f"step_{target}.zip"
    out = folder / f"eval_{target}.csv"
    if out.exists():
        return
    # Use a separate set of targets for the pilot and the formal comparison.
    start, count = (10000, 100) if full else (20000, 32)
    own = env is None
    env = env or CONTROLS[mode]()
    if type(env) is not CONTROLS[mode]:
        raise ValueError("Checkpoint and control mode do not match")
    try:
        policy = load_policy(env, path)
        with ZipFile(path) as z:
            actual = json.loads(z.read("data"))["num_timesteps"]
        results = []
        for seed in range(start, start + count):
            obs, info = env.reset(seed=seed)
            best, length = info["distance_to_goal"], 0.0
            initial = at300 = best
            sat = 0
            while True:
                pos = info["ee_pos"]
                a = policy.predict(obs, deterministic=True)[0]
                sat += np.count_nonzero(np.abs(a) >= 1)
                if not env.steps:
                    first = json.dumps(a.tolist())
                obs, _, done, timeout, info = env.step(a)
                best = min(best, info["distance_to_goal"])
                length += float(np.linalg.norm(info["ee_pos"] - pos))
                if env.steps <= 300:
                    at300 = info["distance_to_goal"]
                if done or timeout:
                    break
            results.append(dict(control=mode, target=target, actual=actual, seed=seed,
                                x=env.goal[0], y=env.goal[1], z=env.goal[2],
                                success=int(done), steps=env.steps, min_mm=best * 1000,
                                final_mm=info["distance_to_goal"] * 1000, path_m=length,
                                initial_mm=initial*1000, at300_mm=at300*1000,
                                saturated_fraction=sat/(7*env.steps), first=first))
        write_csv(out, results)
        print(mode, target, "hits", sum(r["success"] for r in results), "/", count, flush=True)
    finally:
        if own:
            env.close()


def summary(root):
    records = []
    goals = None
    for mode in CONTROLS:
        for path in sorted((root / mode).glob("eval_*.csv"), key=lambda p: int(p.stem[5:])):
            with path.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            batch = [(r["seed"], r["x"], r["y"], r["z"]) for r in rows]
            if goals is not None and goals != batch:
                raise ValueError("Inconsistent evaluation targets")
            goals = batch
            closest = np.array([float(r["min_mm"]) for r in rows])
            hit_steps = [int(r["steps"]) for r in rows if int(r["success"])]
            records.append(dict(control=mode, target=rows[0]["target"], actual=rows[0]["actual"],
                                goals=len(rows), hits=len(hit_steps),
                                success_pct=100 * len(hit_steps) / len(rows),
                                within_10mm=int(sum(closest < 10)), within_80mm=int(sum(closest < 80)),
                                median_min_mm=round(float(np.median(closest)), 3),
                                median_final_mm=round(float(np.median([float(r["final_mm"]) for r in rows])), 3),
                                median_success_steps=np.median(hit_steps) if hit_steps else "",
                                distinct_first=len({r["first"] for r in rows}),
                                mean_sat_pct=round(100*np.mean([float(r["saturated_fraction"]) for r in rows]),2),
                                closer300=sum(float(r["at300_mm"]) < float(r["initial_mm"]) for r in rows),
                                median300_mm=round(np.median([float(r["at300_mm"]) for r in rows]),3),
                                median_path_m=round(float(np.median([float(r["path_m"]) for r in rows])), 4)))
    if records:
        write_csv(root / "summary.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    for name in CONTROLS:
        config = args.folder / name / "config.json"
        if not config.exists():
            continue
        targets = json.loads(config.read_text())["targets"]
        for t in targets:
            if (config.parent / f"step_{t}.zip").exists():
                evaluate(args.folder, name, t, max(targets) >= 10_000_000)
    summary(args.folder)
