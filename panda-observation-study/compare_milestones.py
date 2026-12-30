"""Compare two existing milestones of one observation group on the paired test goals."""
import argparse
import numpy as np

from compare import group_data
from evaluate import summary, write_csv
from reach_env import ROOT
from reach_reward import GROUPS


def compare_milestones(root, group, first, last):
    if first >= last:
        raise ValueError("Expected increasing training steps")
    records = []
    signatures = []
    for target in (first, last):
        meta, rows = group_data(root, group, target)
        ppo = meta["ppo"]
        actual = ppo.pop("num_timesteps")
        updates = ppo.pop("_n_updates")
        if updates * ppo["n_steps"] * ppo["n_envs"] != actual * ppo["n_epochs"]:
            raise ValueError("Unexpected PPO update count")
        print("Training steps", actual, "update epochs", updates)
        records.append(rows)
        signatures.append(meta)
    if signatures[0] != signatures[1]:
        raise ValueError("Training configurations do not match")

    paired = []
    metrics = ("success", "steps", "min_mm", "final_mm", "at300_mm", "path_m", "saturated_fraction")
    for a,b in zip(*records, strict=True):
        row = {k:a[k] for k in ("seed", "x", "y", "z", "initial_mm")}
        if any(row[k] != b[k] for k in row):
            raise ValueError("Goals or starting distances differ")
        for k in metrics:
            row[f"{k}_{first}"] = a[k]
            row[f"{k}_{last}"] = b[k]
        row["min_improvement_mm"] = float(a["min_mm"]) - float(b["min_mm"])
        row["final_improvement_mm"] = float(a["final_mm"]) - float(b["final_mm"])
        paired.append(row)
    for k in metrics[2:]:
        x,y = [np.array([float(r[k]) for r in batch]) for batch in records]
        print(k, "lower / equal / higher:", int(sum(y<x)), int(sum(y==x)), int(sum(y>x)),
              "median change", round(float(np.median(y-x)),5))
    for batch in records:
        hits = [int(r["seed"]) for r in batch if int(r["success"])]
        print(batch[0]["target"], "successes", hits, "best mm", min(float(r["min_mm"]) for r in batch))
    write_csv(root/group/f"paired_{first}_{last}.csv", paired)
    summary(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=GROUPS, default="B")
    p.add_argument("--first", type=int, default=1_000_000)
    p.add_argument("--last", type=int, default=5_000_000)
    args = p.parse_args()
    compare_milestones(ROOT/"checkpoints"/"observations", args.group, args.first, args.last)
