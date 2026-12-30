"""Verify paired evaluation data and write an analysis table for one milestone."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluate_rewards import summary, write_csv
from reach_env import ROOT


def read_group(folder, mode, steps):
    run = folder / mode
    config = json.loads((run / "config.json").read_text())
    if config["control"] != mode:
        raise ValueError("Wrong control mode")
    with ZipFile(run / f"step_{steps}.zip") as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt checkpoint")
        data = json.loads(z.read("data"))
        actual = data["num_timesteps"]
    with (run / f"eval_{steps}.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(range(10000, 10100)):
        raise ValueError("Expected all 100 formal seeds in order")
    for r in rows:
        if r["control"] != mode or int(r["actual"]) != actual or int(r["target"]) != steps:
            raise ValueError("Evaluation/checkpoint mismatch")
        if (float(r["min_mm"]) < 5) != bool(int(r["success"])):
            raise ValueError("Success flag disagrees with the 5 mm threshold")
    signature = {k: v for k,v in config.items() if k not in {"control", "offset_rad"}}
    signature["initial"] = (run / "initial.sha256").read_text().strip()
    signature["ppo"] = {k: data[k] for k in ("num_timesteps", "n_steps", "batch_size",
                                              "gamma", "n_epochs", "learning_rate", "seed")}
    return signature, rows


def compare(folder, steps):
    ref, absolute = read_group(folder, "absolute", steps)
    trial, delta = read_group(folder, "delta", steps)
    if ref != trial:
        raise ValueError("Inconsistent starting weights, sources, or training configuration")
    pairs = []
    for a,d in zip(absolute, delta, strict=True):
        common = ("seed", "x", "y", "z", "initial_mm")
        if any(a[k] != d[k] for k in common):
            raise ValueError("Targets do not match")
        pair = {k:a[k] for k in common}
        for field in ("success", "steps", "min_mm", "final_mm", "at300_mm", "path_m",
                      "saturated_fraction"):
            pair["absolute_" + field] = a[field]
            pair["delta_" + field] = d[field]
        pair["min_improvement_mm"] = float(a["min_mm"]) - float(d["min_mm"])
        pairs.append(pair)
    write_csv(folder / f"paired_{steps}.csv", pairs)
    summary(folder)
    print("Verified same initial weights and PPO settings", ref["ppo"])
    for key in ("min_mm", "final_mm", "at300_mm", "path_m", "saturated_fraction"):
        diff = np.array([float(a[key])-float(d[key]) for a,d in zip(absolute, delta)])
        print(key, "delta lower", sum(diff>0), "ties", sum(diff==0),
              "median(absolute - delta)", round(float(np.median(diff)),5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--folder", type=Path, default=ROOT/"checkpoints"/"control_full")
    args = parser.parse_args()
    compare(args.folder, args.steps)
