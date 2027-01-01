"""Repeat calibration and testing from scratch. Summarize paired seed means."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from kairos import POLICIES, experiment, save_trace


def run_one(args):
    seed, out = args
    _, train, test = experiment(seed)
    if out:
        save_trace(out / f"seed-{seed}.csv", train + test, seed)
    return [np.mean([r[p].after for r in test]) for p in POLICIES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, help="write per-trial CSV files and means")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    seeds = range(2028, 2048)
    jobs = [(seed, args.out) for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = np.array(list(pool.map(run_one, jobs)))
    if args.out:
        with (args.out / "means.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["seed", *POLICIES])
            for seed, row in zip(seeds, results):
                writer.writerow([seed, *row])
    rng = np.random.default_rng(42)
    idx = rng.integers(len(seeds), size=(10000, len(seeds)))
    print("20 independent calibrations, each 240 training + 160 test trials")
    print("Policy      Mean loss   Difference vs KAIROS [paired seed bootstrap 95%]   W/T/L for KAIROS")
    for name, values in zip(POLICIES, results.T):
        diff = values - results[:, POLICIES.index("kairos")]
        lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        w, l = np.sum(diff > 1e-10), np.sum(diff < -1e-10)
        print(f"{name:10}  {values.mean():.5f}     {diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"
              f"   {w}/{len(seeds) - w - l}/{l}")


if __name__ == "__main__":
    main()
