"""Frozen-policy simulation of bounded integral goal feedback for B and Q2.

The true target, success threshold, simulation and action mapping stay fixed.
Only the goal coordinates and relative error presented to the actor change.
"""
import argparse
import csv
import statistics
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch

from reach_env import ROOT
from reach_reward import RelativeReachEnv


def actor_from(path):
    # Policy.predict(deterministic=True) only needs these three linear layers.
    net = torch.nn.Sequential(torch.nn.Linear(13, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 7))
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu",
                             weights_only=True)
    for layer, prefix in [(0, "mlp_extractor.policy_net.0"),
                          (2, "mlp_extractor.policy_net.2"), (4, "action_net")]:
        net[layer].load_state_dict({k: weights[f"{prefix}.{k}"] for k in ("weight", "bias")})
    return net.eval()


def adjust(obs, offset, dt, gain, limit):
    # Error is always measured relative to the REAL goal. Reset on leaving
    # the near region to prevent the integrator pushing a lost target away.
    error = obs[10:13]
    if error @ error >= .05**2:
        offset.fill(0)
        return obs
    offset += gain * dt * error
    radius = np.linalg.norm(offset)
    if radius > limit:
        offset *= limit / radius
    corrected = obs.copy()
    corrected[7:10] += offset
    corrected[10:13] += offset
    return corrected


@torch.inference_mode()
def run(env, actor, seed, gain, limit):
    obs, info = env.reset(seed=seed)
    target = env.goal.copy()
    best = info["distance_to_goal"]
    offset = np.zeros(3)
    length = 0.
    max_bias = 0.
    while True:
        if gain:
            obs = adjust(obs, offset, env.model.opt.timestep, gain, limit)
            max_bias = max(max_bias, float(offset @ offset))
        cmd = actor(torch.from_numpy(obs)[None]).clamp(-1, 1)[0].numpy()
        prev = info["ee_pos"]
        obs, _, done, timeout, info = env.step(cmd)
        length += float(np.linalg.norm(info["ee_pos"] - prev))
        best = min(best, info["distance_to_goal"])
        if done or timeout:
            break
    assert np.array_equal(target, env.goal) and done == (best < .005)
    return dict(seed=seed, gain=gain, limit_mm=limit*1000, success=int(done), steps=env.steps,
                min_mm=best*1000, final_mm=info["distance_to_goal"]*1000,
                path_m=length, max_offset_mm=max_bias**.5*1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["B", "Q2"], default="Q2")
    parser.add_argument("--split", choices=["original", "fresh", "holdout"], default="original")
    parser.add_argument("--gain", type=float, default=4.0, help="Integral gain in 1/s")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if not (0 < args.count <= 100 and 0 < args.gain < float("inf")):
        parser.error("Use 1 to 100 goals and a finite positive gain.")
    torch.set_num_threads(1)
    folder = (ROOT / "checkpoints/formal/Q2" if args.group == "Q2" else
              ROOT.parent / "panda-observation-study/checkpoints/observations/B")
    actor = actor_from(folder / "step_10000000.zip")
    if args.split == "original":
        with (folder / "eval_10000000.csv").open(encoding="utf-8-sig") as f:
            reference = {int(r["seed"]): r for r in csv.DictReader(f)}
        start = 10000
    elif args.split == "fresh":
        start = 51000
    else:
        start = 52000
    out = ROOT / "logs" / f"feedback_limits_{args.group}_{start}_{args.count}_{args.gain:g}.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    with RelativeReachEnv() as env:
        for limit in (0., .05, .10):
            gain = args.gain if limit else 0.
            trials = []
            for seed in range(start, start + args.count):
                row = run(env, actor, seed, gain, limit)
                if args.split == "original" and gain == 0:
                    ref = reference[seed]
                    assert int(ref["steps"]) == row["steps"]
                    assert abs(float(ref["min_mm"]) - row["min_mm"]) < 1e-5
                trials.append(row)
            rows.extend(trials)
            won = [r["steps"] for r in trials if r["success"]]
            print(args.group, start, gain, limit, "hits", len(won), "of", args.count,
                  "median hit step", statistics.median(won) if won else None,
                  "medians", {key: round(statistics.median(r[key] for r in trials), 3)
                              for key in ("min_mm", "final_mm", "path_m", "max_offset_mm")},
                  flush=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
