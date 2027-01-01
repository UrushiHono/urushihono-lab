"""KAIROS sequential: multi-decision trajectories in 10-D Ackley.

The one-decision trial is replaced by a trajectory: after a warmup, the
optimizer faces DECISIONS intervention points. At each point the USD
monitor diagnoses the current state and a policy picks one intervention
for the next segment. State carries over, so choices compound. Segment
gain (loss at the decision point minus loss at segment end) is what the
history learns from. Policies are compared on paired trajectories:
same start, same pre-drawn noise.

Policies: plateau (fixed rule), pooled, blind (history, no amplitude),
estimated (history + loss-only amplitude estimate), oracle (true
amplitude), simple (fixed rule given the same estimate), ucb (UCB1
selection on the estimated table - a standard bandit baseline).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kairos_estimated import AmplitudeEstimator, History, load_module

usd = load_module("usd/usd.py")
ite = load_module("insight-tunneling/ite.py")

ACTIONS = ("hold", "usd", "warm", "hot")
POLICIES = ("plateau", "pooled", "blind", "estimated", "oracle", "simple", "ucb")
TEMPERATURE = {"warm": 0.4, "hot": 1.2}
LR = 0.02
DIM = 10
WARMUP = 60
SEGMENT = 80
DECISIONS = 5
TOTAL = WARMUP + SEGMENT * DECISIONS
BURST, COOL = 40, 15


def run_segment(x, monitor, diagnosis, action, noise_block, scale):
    lr = LR
    schedule = ite.SurrenderModule(t_base=0.0, t_hot=TEMPERATURE.get(action, 0.0),
                                   burst=BURST, cool=COOL)
    if action in TEMPERATURE:
        schedule.trigger()
    g = usd.ackley_grad(x)
    for t, z in enumerate(noise_block):
        if t == 0 and action == "usd":
            if diagnosis == "Oscillation":
                lr /= 2.0
            elif diagnosis == "Plateau":
                lr *= 2.0
            elif diagnosis == "Deep Local Minimum":
                x = x + 0.5 * z
            elif diagnosis == "Saddle Point":
                x = x + 0.3 * g / (np.linalg.norm(g) + 1e-12) + 0.1 * z
            else:
                raise ValueError("Unknown diagnosis")
        x = x - lr * g + np.sqrt(2.0 * lr * schedule.temperature()) * z * scale
        g = usd.ackley_grad(x)
        monitor.losses.append(usd.ackley(x))
        monitor.grad_norms.append(float(np.linalg.norm(g)))
        monitor.positions.append(x.copy())
    return x


def warmup(x, monitor, warmup_rng, warmup_temp, scale):
    g = usd.ackley_grad(x)
    for _ in range(WARMUP):
        x = x - LR * g
        if warmup_temp > 0:
            x = x + np.sqrt(2 * LR * warmup_temp) * scale * warmup_rng.standard_normal(DIM)
        g = usd.ackley_grad(x)
        monitor.losses.append(usd.ackley(x))
        monitor.grad_norms.append(float(np.linalg.norm(g)))
        monitor.positions.append(x.copy())
    return x


def draw_streams(seed, test, index):
    seq = np.random.SeedSequence([seed, int(test), index]).spawn(4)
    return tuple(np.random.default_rng(s) for s in seq)


def start_state(init_rng, warmup_rng, warmup_temp):
    amp = "wild" if init_rng.random() < 0.5 else "calm"
    scale = 2.0 if amp == "wild" else 0.5
    radius = 0.4 if init_rng.random() < 0.25 else 4.0
    x0 = init_rng.uniform(-radius, radius, size=DIM)
    monitor = usd.USD(lr=LR, window=25)
    x = warmup(x0.copy(), monitor, warmup_rng, warmup_temp, scale)
    signal = AmplitudeEstimator.features(monitor.losses)
    return x, amp, scale, signal, monitor


class UCBAgent:
    """UCB1 selection over the estimated table's local evidence."""

    def __init__(self, table):
        self.table = table

    def choose(self, context):
        evidence = self.table.local.get(context, {})
        if not all(evidence.get(a) for a in ACTIONS):
            return self.table.choose(context)
        total = sum(len(v) for v in evidence.values())
        return max(ACTIONS, key=lambda a: np.mean(evidence[a])
                   + np.sqrt(2.0 * np.log(total) / len(evidence[a])))


def simulate(seed, test, index, warmup_temp, tables, estimator, mode):
    """mode: 'explore' (training) or a policy name (evaluation)."""
    init, perturb, policy_rng, warmup_rng = draw_streams(seed, test, index)
    x, truth, scale, signal, monitor = start_state(init, warmup_rng, warmup_temp)
    noise = perturb.standard_normal((TOTAL, DIM))
    guess = estimator.predict(signal) if estimator else truth
    ucb = UCBAgent(tables["estimated"]) if tables else None
    step = WARMUP
    for d in range(DECISIONS):
        diagnosis = monitor._diagnose() or "none"
        before = usd.ackley(x)
        band = "low" if before < 3.0 else "high"
        if diagnosis == "none":
            action = "hold"
        elif mode == "explore":
            action = tables["blind"].explore((diagnosis, band), policy_rng)
        elif mode == "plateau":
            action = "hold" if diagnosis == "Plateau" else "hot"
        elif mode == "pooled":
            action = tables["blind"].choose()
        elif mode == "blind":
            action = tables["blind"].choose((diagnosis, band, "*"))
        elif mode == "estimated":
            action = tables["estimated"].choose((diagnosis, band, guess))
        elif mode == "oracle":
            action = tables["oracle"].choose((diagnosis, band, truth))
        elif mode == "simple":
            action = "hold" if diagnosis == "Plateau" else ("warm" if guess == "wild" else "hot")
        elif mode == "ucb":
            action = ucb.choose((diagnosis, band, guess))
        else:
            raise ValueError(mode)
        block = noise[step:step + SEGMENT]
        x = run_segment(x, monitor, diagnosis, action, block, scale)
        step += SEGMENT
        after = usd.ackley(x)
        if mode == "explore" and diagnosis != "none":
            from kairos_estimated import Event
            for name, label in (("blind", "*"), ("estimated", guess), ("oracle", truth)):
                tables[name].observe(Event("train", index, diagnosis, band, action, before, after, label))
    return usd.ackley(x), truth, guess


def run(job):
    seed, warmup_temp, ntrain, ntest = job
    # estimator fit on training starts
    signals, truths = [], []
    for i in range(ntrain):
        init, _, _, warmup_rng = draw_streams(seed, False, i)
        _, truth, _, signal, _ = start_state(init, warmup_rng, warmup_temp)
        signals.append(signal)
        truths.append(truth)
    estimator = AmplitudeEstimator().fit(signals)
    tables = {"blind": History(), "estimated": History(), "oracle": History()}
    for i in range(ntrain):
        simulate(seed, False, i, warmup_temp, tables, estimator, "explore")
    finals = {p: [] for p in POLICIES}
    correct = []
    for i in range(ntest):
        for p in POLICIES:
            final, truth, guess = simulate(seed, True, i, warmup_temp, tables, estimator, p)
            finals[p].append(final)
        correct.append(truth == guess)
    return [seed, warmup_temp, float(np.mean(correct)),
            *[float(np.mean(finals[p])) for p in POLICIES]]


def summary(rows):
    for temp in sorted(set(r[1] for r in rows)):
        data = np.array([r[2:] for r in rows if r[1] == temp])
        print(f"\n=== warmup_temp={temp}  seeds={len(data)}  estimator accuracy={data[:,0].mean():.4f}")
        est = data[:, 1 + POLICIES.index("estimated")]
        rng = np.random.default_rng(42)
        idx = rng.integers(len(data), size=(10000, len(data)))
        for j, name in enumerate(POLICIES):
            col = data[:, 1 + j]
            delta = col - est
            lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
            print(f"  {name:10} final loss={col.mean():.4f}  vs estimated {delta.mean():+.4f}  95%=[{lo:+.4f}, {hi:+.4f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--start", type=int, default=3100)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--train", type=int, default=120)
    ap.add_argument("--test", type=int, default=40)
    args = ap.parse_args()
    jobs = [(s, t, args.train, args.test)
            for s in range(args.start, args.start + args.seeds)
            for t in (0.0, 0.001)]
    if args.workers == 1:
        rows = [run(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run, jobs))
    summary(rows)


if __name__ == "__main__":
    main()
