"""Check the A/B/C checkpoints, verify target pairing, and export per-goal differences."""
import argparse
import csv
import json
from zipfile import ZipFile

import numpy as np

from evaluate import summary, write_csv
from policy import load_policy
from reach_env import ROOT
from reach_reward import GROUPS

FIELDS = ("num_timesteps", "_n_updates", "n_envs", "seed", "n_steps", "batch_size",
          "learning_rate", "gamma", "gae_lambda", "n_epochs", "ent_coef", "vf_coef",
          "max_grad_norm", "normalize_advantage", "target_kl", "clip_range_vf", "use_sde")


def group_data(root, name, steps):
    group = root / name
    meta = json.loads((group / "config.json").read_text())
    expected = {"A": 10, "B": 13, "C": 20}[name]
    if meta.pop("group") != name or meta.pop("observation_dim") != expected:
        raise ValueError("Observation group mismatch")
    weights = group / f"step_{steps}.zip"
    with ZipFile(weights) as z:
        if z.testzip() is not None:
            raise ValueError("Checkpoint is corrupt")
        data = json.loads(z.read("data"))
    with GROUPS[name]() as env:
        if env.observation_space.shape != (expected,):
            raise ValueError("Unexpected observation dimensions")
        policy = load_policy(env, weights)
        params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        print(name, expected, "inputs,", params, "policy parameters")
    meta["ppo"] = {k: data[k] for k in FIELDS}
    meta["architecture"] = {k: data["policy_kwargs"][k] for k in ("net_arch", "activation_fn")}
    clip = data["clip_range"]
    meta["clip_range"] = clip["value_schedule"] if isinstance(clip, dict) else clip
    actual = data["num_timesteps"]
    if not steps <= actual < steps + data["n_steps"] * data["n_envs"]:
        raise ValueError("Wrong training milestone")
    with (group / f"eval_{steps}.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(range(10000,10100)):
        raise ValueError("Expected 100 different goals in seed order")
    for r in rows:
        if r["group"] != name or int(r["target"]) != steps or int(r["actual"]) != actual:
            raise ValueError("Metrics do not match checkpoint")
        if (float(r["min_mm"]) < 5) != bool(int(r["success"])):
            raise ValueError("Unexpected success threshold")
        if not int(r["success"]) and int(r["steps"]) != 1500:
            raise ValueError("Unexpected timeout")
    return meta, rows


def compare(root, steps):
    data = {}
    reference = None
    for name in GROUPS:
        meta, data[name] = group_data(root, name, steps)
        if reference is not None and meta != reference:
            raise ValueError("Settings must match apart from observation dimensions")
        reference = meta
    print("PPO", reference["ppo"])
    pairs = []
    keys = ("seed","x","y","z","initial_mm")
    for records in zip(*data.values(), strict=True):
        common = {key:records[0][key] for key in keys}
        row = dict(common)
        for name, record in zip(GROUPS, records, strict=True):
            if any(common[k]!=record[k] for k in keys):
                raise ValueError("Goal or initial state mismatch")
            for k in ("success","steps","min_mm","final_mm","at300_mm","path_m","saturated_fraction"):
                row[f"{name}_{k}"] = float(record[k])
        for prev,new in (("A","B"), ("B","C"), ("A","C")):
            row[f"{prev}_minus_{new}_mm"] = row[prev+"_min_mm"]-row[new+"_min_mm"]
        pairs.append(row)
    for prev,new in (("A","B"), ("B","C"), ("A","C")):
        for metric in ("min_mm","final_mm","at300_mm","path_m","saturated_fraction"):
            diff = np.array([r[prev+"_"+metric]-r[new+"_"+metric] for r in pairs])
            print(f"{new} vs {prev} {metric}: lower {sum(diff>0)}, ties {sum(diff==0)}, "
                  f"median({prev}-{new}) {np.median(diff):.5f}")
    write_csv(root / f"paired_{steps}.csv", pairs)
    summary(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    args = parser.parse_args()
    compare(ROOT/"checkpoints"/"observations", args.steps)
