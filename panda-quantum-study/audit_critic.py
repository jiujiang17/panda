"""Compare frozen B/Q2 value predictions with sampled discounted returns.

Use fresh targets and common Gaussian noise, as in stochastic PPO collection.
Each policy visits its own states. This is a diagnostic, not a training run or
a substitute for the deterministic success test. No model is updated.
"""
import argparse
import json
from zipfile import ZipFile

import numpy as np
import torch

from evaluate import write_csv
from reach_env import ROOT
from reach_reward import RelativeReachEnv
from variants import load_policy


def returns(rewards, gamma):
    out = np.empty(len(rewards))
    total = 0.
    for i in reversed(range(len(rewards))):
        total = rewards[i] + gamma * total
        out[i] = total
    return out


@torch.no_grad()
def collect(env, policy, seed, gamma):
    obs, _ = env.reset(seed=seed)
    noise = torch.from_numpy(np.random.default_rng(seed + 1_000_000).standard_normal(
        (env.max_steps, 7), dtype=np.float32))
    actor = torch.nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net)
    std = policy.log_std.exp()
    states, rewards = [], []
    for eps in noise:
        states.append(obs)
        mean = actor(torch.from_numpy(obs)[None])[0]
        action = (mean + eps * std).clamp(-1, 1).numpy()
        obs, reward, done, timeout, _ = env.step(action)
        rewards.append(reward)
        if done or timeout:
            break
    # No bootstrap from the model being evaluated. For time limits, leave
    # at least 500 further rewards after each scored state (gamma^500 < .007).
    stop = len(states) if done else len(states) - 500
    idx = np.arange(0, stop, 20)
    return np.asarray(states)[idx], returns(rewards, gamma)[idx], idx


@torch.no_grad()
def audit(mode, path, start, count):
    with ZipFile(path) as f:
        meta = json.loads(f.read("data"))
    if meta["gamma"] != .99 or meta["use_sde"]:
        raise ValueError("Expected the project's PPO settings")
    with RelativeReachEnv() as env:
        policy = load_policy(env, path, mode)
        trials = [collect(env, policy, seed, meta["gamma"]) for seed in range(start, start + count)]
    states, targets, steps = (np.concatenate(x) for x in zip(*trials))
    seeds = np.repeat(np.arange(start, start + count), [len(t[1]) for t in trials])
    x = torch.from_numpy(states)
    pred = torch.cat([policy.predict_values(b) for b in x.split(512)]).flatten().numpy()
    assert np.isfinite(pred).all() and np.isfinite(targets).all()
    print(mode, meta["num_timesteps"], "actor std", policy.log_std.exp().numpy().round(3))
    for name, keep in [("all", steps >= 0), ("early", steps < 200), ("later", steps >= 200)]:
        if not keep.any():
            continue
        v, g = pred[keep], targets[keep]
        print(name, len(v), "V mean/std", round(float(v.mean()), 3), round(float(v.std()), 3),
              "G mean/std", round(g.mean(), 3), round(g.std(), 3),
              "MAE", round(np.abs(g-v).mean(), 3),
              "EV", round(1 - np.var(g-v)/np.var(g), 3) if np.var(g) else None,
              flush=True)
    return [dict(group=mode, actual=meta["num_timesteps"], seed=seed, step=step,
                 distance_mm=np.linalg.norm(state[-3:])*1000, value=v, discounted=g)
            for seed, step, state, v, g in zip(seeds, steps, states, pred, targets, strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--start", type=int, default=41000)
    p.add_argument("--millions", type=int, choices=[1, 5, 10], default=10)
    args = p.parse_args()
    if args.count < 1 or args.start < 0:
        p.error("Use positive count and non-negative start")
    torch.set_num_threads(1)
    b = ROOT.parent / "panda-observation-study/checkpoints/observations/B"
    q = ROOT / "checkpoints/formal/Q2"
    rows = []
    for mode, folder in [("B", b), ("Q2", q)]:
        path = folder / f"step_{args.millions * 1_000_000}.zip"
        rows.extend(audit(mode, path, args.start, args.count))
    out = ROOT / "logs" / f"critic_{args.millions}M_{args.start}_{args.count}.csv"
    out.parent.mkdir(exist_ok=True)
    write_csv(out, rows)
    print(out)


if __name__ == "__main__":
    main()
