"""Evaluate distance-based joint command limits on two frozen Q1 checkpoints."""
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
import torch

from evaluate import write_csv
from policy import load_policy
from reach_env import ROOT
from reach_reward import RelativeReachEnv

MODELS = (4573184, 5000000)
SOURCE = ROOT / "checkpoints" / "paired100" / "Q1"
OUT = ROOT / "checkpoints" / "adaptive_eval"
# Per-joint target offsets (radians). The same candidate must work on both models.
LIMITS = {"absolute": None, "tight": (.01, .04), "proposed": (.03, .10), "loose": (.06, .20)}
SPLITS = {"screen": range(10000,10100), "holdout": range(30000,30100)}


def smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def offset_limit(distance, limits, full):
    near, middle = limits
    if distance <= .05:
        return near + (middle-near)*smooth((distance-.020)/.010)
    return middle + (full-middle)*smooth((distance-.05)/.05)


class LimitedReachEnv(RelativeReachEnv):
    """Change only the mapping from a clipped action to a joint command."""
    mode = "absolute"

    def target_angles(self, action):
        target = super().target_angles(action)
        limits = LIMITS[self.mode]
        # previous_distance is the distance of the current observation before step().
        d = self.previous_distance
        if limits is None or d >= .100:
            return target
        k = offset_limit(d, limits, self.high-self.low)
        q = self.data.qpos[:7]
        return np.clip(q + np.clip(target-q, -k, k), self.low, self.high)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def optional_median(xs):
    return round(median(xs), 6) if xs else ""


def episode(env, actor, mode, seed, step, split):
    env.mode = mode
    obs, info = env.reset(seed=seed)
    best = info["distance_to_goal"]
    sat = 0
    length = 0.
    speed20 = None
    first20 = None
    for _ in range(env.max_steps):
        prev = info["ee_pos"]
        # Deterministic diagonal-Gaussian policy: clipped mean, no critic evaluation.
        action = actor(torch.from_numpy(obs).unsqueeze(0)).clamp(-1, 1)[0].numpy()
        sat += np.count_nonzero(np.abs(action) >= 1)
        obs, _, done, timeout, info = env.step(action)
        distance = info["distance_to_goal"]
        moved = math.dist(prev, info["ee_pos"])
        length += moved
        best = min(best, distance)
        if speed20 is None and distance < .020:
            speed20 = moved / env.model.opt.timestep
            first20 = env.steps
        if done or timeout:
            break
    assert done == (best < .005) and (done or env.steps == 1500)
    return dict(split=split, model=step, mode=mode, seed=seed, x=env.goal[0], y=env.goal[1],
                z=env.goal[2], success=int(done), steps=env.steps, min_mm=1000*best,
                final_mm=1000*distance, path_m=length, speed20_mps=speed20,
                entry20_step=first20, saturated_fraction=sat/(7*env.steps))


def summarize(rows, base):
    assert len(rows)==len(base)==100
    for r,b in zip(rows,base,strict=True):
        assert all(r[k]==b[k] for k in ("seed","x","y","z"))
    matched = [(r,b) for r,b in zip(rows,base) if r["speed20_mps"] is not None
               and b["speed20_mps"] is not None]
    stats = {k:rows[0][k] for k in ("split","model","mode")}
    stats.update(n=len(rows), hits=sum(r["success"] for r in rows),
        gained=sum(r["success"]>b["success"] for r,b in zip(rows,base)),
        lost=sum(r["success"]<b["success"] for r,b in zip(rows,base)))
    for tol in (10,20,50,80):
        stats[f"under_{tol}mm"] = sum(r["min_mm"]<tol for r in rows)
    for k in ("min_mm","final_mm","path_m"):
        stats["median_"+k] = optional_median([r[k] for r in rows])
    stats.update(final_under_20mm=sum(r["final_mm"]<20 for r in rows),
        paired_entries=len(matched),
        speed_base_mps=optional_median([b["speed20_mps"] for r,b in matched]),
        speed_test_mps=optional_median([r["speed20_mps"] for r,b in matched]),
        n_closer=sum(r["min_mm"]<b["min_mm"] for r,b in zip(rows,base)),
        mean_sat_pct=round(100*np.mean([r["saturated_fraction"] for r in rows]),3))
    return stats


def verify_baseline(step, rows):
    previous = read(SOURCE / f"eval_{step}.csv")
    for x,y in zip(previous,rows,strict=True):
        assert all(int(x[k])==y[k] for k in ("seed","steps","success"))
        for key in ("x","y","z","min_mm","final_mm","path_m"):
            if abs(float(x[key])-y[key])>1e-6:
                raise AssertionError((step,y["seed"],key,x[key],y[key]))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    actors = {}
    metadata = {"limits_rad":LIMITS, "models":{}, "selection":"most pooled hits, then smallest pooled median minimum distance",
                "seeds":{k:[v.start,v.stop-1] for k,v in SPLITS.items()}}
    with LimitedReachEnv() as env:
        for step in MODELS:
            path = SOURCE/f"step_{step}.zip"
            with ZipFile(path) as archive:
                actual = json.loads(archive.read("data"))["num_timesteps"]
            metadata["models"][step]=dict(actual=actual, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            policy=load_policy(env,path)
            actors[step]=torch.nn.Sequential(policy.mlp_extractor.policy_net,policy.action_net).eval()
            x,_=env.reset(seed=10000)
            np.testing.assert_array_equal(actors[step](torch.from_numpy(x)[None]).clamp(-1,1)[0].numpy(),
                                          policy.predict(x,deterministic=True)[0])
        results = []
        screened = {mode:[] for mode in LIMITS if mode!="absolute"}
        candidates = list(LIMITS)
        for split,seeds in SPLITS.items():
            for step,actor in actors.items():
                for mode in candidates:
                    t=time.perf_counter()
                    rows=[episode(env,actor,mode,s,step,split) for s in seeds]
                    if mode=="absolute":
                        base=rows
                        if split=="screen":
                            verify_baseline(step,rows)
                    elif split=="screen":
                        screened[mode].extend(rows)
                    stats=summarize(rows,base)
                    results.append(stats)
                    write_csv(OUT/f"{split}_{step}_{mode}.csv",rows)
                    write_csv(OUT/"summary.csv",results)
                    print(split,step,mode,"hits",stats["hits"],"under20",stats["under_20mm"],
                          "median mm",stats["median_min_mm"],"seconds",round(time.perf_counter()-t,1),flush=True)
            if split=="screen":
                def score(mode):
                    return (-sum(r["success"] for r in screened[mode]),
                            median(r["min_mm"] for r in screened[mode]))
                chosen=min(screened,key=score)
                candidates=["absolute",chosen]
                metadata["chosen"]=chosen
                print("Independent comparison:",chosen,flush=True)
                (OUT/"config.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("Complete",OUT,flush=True)


if __name__=="__main__":
    main()
