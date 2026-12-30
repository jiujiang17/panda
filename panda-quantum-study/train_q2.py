"""Local Q2 run, keeping each million-step checkpoint and its 100 paired tests."""
import argparse
from datetime import datetime

import torch

from reach_env import ROOT
from study import saved_steps, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true", help="Continue a stopped experiment")
    p.add_argument("--until", type=int, choices=range(1, 11), default=10,
                   help="Cumulative training target in millions of steps (default: 10)")
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = ROOT / "checkpoints" / "formal" / "Q2"
    if folder.exists() and not args.resume:
        p.error("Existing Q2 run. Use --resume only after the earlier process has stopped.")
    print(datetime.now().isoformat(timespec="seconds"), "Q2 | seed 42 | absolute | Q1 reward | CPU", flush=True)
    for target in range(1_000_000, args.until * 1_000_000 + 1, 1_000_000):
        path = folder / f"step_{target}.zip"
        result = folder / f"eval_{target}.csv"
        if path.exists() and result.exists():
            continue
        print("Target", target, flush=True)
        train(folder, "Q2", target, 42, full=True, resume=args.resume or target>1_000_000)
        if not (target <= saved_steps(path) < target + 2048 and result.exists()):
            raise RuntimeError(f"Check milestone {target}")
        print(datetime.now().isoformat(timespec="seconds"), "Verified", path, flush=True)
    print(f"Q2 {args.until}M training and evaluation complete", flush=True)


if __name__ == "__main__":
    main()
