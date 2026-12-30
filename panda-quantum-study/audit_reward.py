"""Reconstruct each reward term for an existing frozen Q1 model, without training."""
import csv
import math
from pathlib import Path
import numpy as np
import torch

from evaluate import write_csv
from policy import load_policy
from reach_env import ROOT
from reach_reward import RelativeReachEnv


@torch.inference_mode()
def audit():
    folder = ROOT / "checkpoints" / "paired100" / "Q1"
    with (folder / "eval_5000000.csv").open(encoding="utf-8-sig") as f:
        reference = list(csv.DictReader(f))
    assert [int(r['seed']) for r in reference] == list(range(10000, 10100))
    records = []
    with RelativeReachEnv() as env:
        policy = load_policy(env, folder / "step_5000000.zip")
        actor = torch.nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net)
        for row in reference:
            seed = int(row["seed"])
            x, info = env.reset(seed=seed)
            total = np.zeros(10)
            discounted = 0.
            best = info["distance_to_goal"]
            for t in range(env.max_steps):
                previous = info
                last = env.prev_action
                a = actor(torch.from_numpy(x)[None]).clamp(-1, 1)[0].numpy().astype(float)
                x, reward, success, timeout, info = env.step(a)
                d = info["distance_to_goal"]
                best = min(best, d)
                length = math.dist(previous["ee_pos"], info["ee_pos"])
                q = env.data.qpos[:7]
                parts = np.array([
                    40*(previous["distance_to_goal"]-d), 20*(d < .005),
                    -(d+.2*d/(d+.02)+.01), -3*length,
                    -.08*max(0.,1-d/.08)*min(length/.002,3.),
                    -.01*np.linalg.norm(a-last),
                    -.02*math.acos(np.clip(-env.ee.xmat[8],-1,1)),
                    -.5*np.abs(q-q.clip(env.low,env.high)).sum(),
                    -.5*env.has_other_contact(), -10*(t+1>=1500 and not success)])
                if abs(parts.sum()-reward)>1e-8 or success!=(d<.005):
                    raise AssertionError((seed,t,parts,reward))
                total += parts
                discounted += .99**t*reward
                if success or timeout:
                    break
            assert int(row["steps"])==t+1 and abs(best*1000-float(row["min_mm"]))<1e-6
            terms = dict(zip(("progress","success_bonus","distance_cost","path","near_speed",
                              "action_change","tilt","limit","contact","timeout_penalty"),total))
            records.append(dict(seed=seed,steps=t+1,success=int(success),min_mm=best*1000,
                                discounted=discounted,raw_return=total.sum(),**terms))
    write_csv(ROOT / "logs" / "Q1_5M_reward_audit.csv", records)
    print("Verified steps", sum(r["steps"] for r in records))
    print("Mean per episode", {k:round(float(np.mean([r[k] for r in records])),4) for k in records[0]})
    for i,r in enumerate(sorted(records,key=lambda r:-r["discounted"]),1):
        if r["success"]:
            print("successful episode, discounted rank",i,r)


if __name__ == "__main__":
    audit()
