"""Schedule selection, measured independently (FOLLOWUP section 11).

Section 10 showed the deviation learner cannot rescue a bad
base schedule, so before combining anything, this measures the
selection problem on its own:

1. A small pool of fixed five-move schedules is evaluated on
   every task (test loss, fresh eval seeds) - the full table.
2. Selection: for each task, each candidate is scored on
   separate selection seeds by validation loss only, the
   argmin is picked, and the picked schedule's test loss is
   compared with the test-best candidate and with the section-8
   schedule. Test data never enters the selection.

Requires kairos_fork.py.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import kairos_fork as kf
import kairos_real as base

CANDIDATES = {
    "wwwHH": ("warm", "warm", "warm", "hot", "hot"),
    "hhhhh": ("hold",) * 5,
    "uuuuu": ("usd",) * 5,
    "wwwww": ("warm",) * 5,
    "HHHHH": ("hot",) * 5,
    "hwwHH": ("hold", "warm", "warm", "hot", "hot"),
    "wHwHH": ("warm", "hot", "warm", "hot", "hot"),
}
EVAL = range(8100, 8164)
SEL = range(9100, 9164)


def play_sched(job):
    dev, seed, sched = job
    state, order, _, _, _ = kf.initial(dev, seed)
    for step in range(kf.N):
        s0 = kf.W + step * kf.S
        state = kf.advance(dev, state, order[s0:s0 + kf.S], sched[step])
    return state.params


def run(tag, seeds, split):
    dev, target, _ = kf.data(tag)
    jobs = [(dev, s, sched) for s in seeds for sched in CANDIDATES.values()]
    with ProcessPoolExecutor(6) as pool:
        params = list(pool.map(play_sched, jobs))
    names = list(CANDIDATES)
    table = {n: [] for n in names}
    k = 0
    for s in seeds:
        for n in names:
            table[n].append(float(base.nll(params[k], target).mean()))
            k += 1
    return {n: float(np.mean(v)) for n, v in table.items()}


def main():
    for tag in ("digits", "wine", "iris"):
        test = run(tag, EVAL, "test")
        sel = run(tag, SEL, "validation")
        picked = min(sel, key=sel.get)
        best = min(test, key=test.get)
        print(f"{tag} test: " + " ".join(f"{n}={v:.6f}" for n, v in test.items()), flush=True)
        print(f"{tag} sel : " + " ".join(f"{n}={v:.6f}" for n, v in sel.items()), flush=True)
        print(f"{tag} picked={picked} (test {test[picked]:.6f}) "
              f"test-best={best} ({test[best]:.6f}) fixed5={test['wwwHH']:.6f}", flush=True)


if __name__ == "__main__":
    main()
