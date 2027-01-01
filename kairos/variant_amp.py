"""Variant of kairos.py: the context carries a per-trial noise-amplitude
label ("calm" / "wild") that scales the Langevin noise in the rollout.
The fixed plateau rule cannot see this variable; the history can.
Follow-up probe for the question: when does remembered experience beat
a fixed rule? See FOLLOWUP.md for results.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def _load(relative_path):
    path = Path(__file__).resolve().parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


usd = _load("usd/usd.py")
ite = _load("insight-tunneling/ite.py")

ACTIONS = ("hold", "usd", "warm", "hot")
TEMPERATURE = {"warm": 0.4, "hot": 1.2}
LR = 0.02
WARMUP, HORIZON = 60, 80
POLICIES = (*ACTIONS, "random", "pooled", "threshold", "plateau", "kairos")


@dataclass(frozen=True)
class Event:
    phase: str
    trial: int
    diagnosis: str
    band: str
    action: str
    before: float
    after: float

    @property
    def gain(self):
        # Signed terminal reward penalizes jumps away from good solutions.
        return self.before - self.after


class History:
    """Balanced exploration, then greedy selection from observed gains."""

    def __init__(self):
        self.local = defaultdict(lambda: defaultdict(list))
        self.total = defaultdict(list)
        self.pending = defaultdict(list)

    def explore(self, context, rng):
        block = self.pending[context]
        if not block:
            block.extend(rng.permutation(ACTIONS).tolist())
        return block.pop()

    def observe(self, event):
        if event.phase != "train" or event.diagnosis == "none":
            raise ValueError("Only diagnosed training events may enter history")
        self.local[event.diagnosis, event.band][event.action].append(event.gain)
        self.total[event.action].append(event.gain)

    def choose(self, context=None):
        evidence = self.local.get(context, {})
        if not all(evidence.get(a) for a in ACTIONS):
            evidence = self.total
        if not all(evidence.get(a) for a in ACTIONS):
            return "hold"
        return max(ACTIONS, key=lambda a: np.mean(evidence[a]))


def prepare(rng):
    # Include near-optimal starts to measure harm from needless reheating.
    amp = "wild" if rng.random() < 0.5 else "calm"
    radius = 0.4 if rng.random() < 0.25 else 4.0
    x = rng.uniform(-radius, radius, size=2)
    monitor = usd.USD(lr=LR, window=25)
    g = usd.ackley_grad(x)
    for _ in range(WARMUP):
        x = x - LR * g
        g = usd.ackley_grad(x)
        monitor.losses.append(usd.ackley(x))
        monitor.grad_norms.append(float(np.linalg.norm(g)))
        monitor.positions.append(x)
    diagnosis = monitor._diagnose() or "none"
    before = usd.ackley(x)
    band = "low" if before < 3.0 else "high"
    return x, before, (diagnosis, band, amp), (2.0 if amp == "wild" else 0.5)


def rollout(start, diagnosis, action, noise, scale=1.0):
    """Compare continuations with identical starts, step counts and noise draws."""
    if action not in ACTIONS or (diagnosis == "none" and action != "hold"):
        raise ValueError("Invalid action for this diagnosis")
    x = start.copy()
    lr = LR
    schedule = ite.SurrenderModule(t_base=0, t_hot=TEMPERATURE.get(action, 0),
                                   burst=40, cool=15)
    if action in TEMPERATURE:
        schedule.trigger()
    for t, z in enumerate(noise):
        g = usd.ackley_grad(x)
        if t == 0 and action == "usd":
            # One application of the rule in USD.run, with its update order.
            if diagnosis == "Oscillation":
                lr /= 2
            elif diagnosis == "Plateau":
                lr *= 2
            elif diagnosis == "Deep Local Minimum":
                x += 0.5 * z
            elif diagnosis == "Saddle Point":
                x += 0.3 * g / (np.linalg.norm(g) + 1e-12) + 0.1 * z
            else:
                raise ValueError("Unknown USD diagnosis")
        x = x - lr * g + np.sqrt(2 * lr * schedule.temperature()) * z * scale
    return usd.ackley(x)


def trial(seed, phase, index, history):
    # Each trial owns three independent streams. Training length cannot shift
    # evaluation draws. All counterfactuals share the same pre-drawn noises.
    streams = np.random.SeedSequence([seed, int(phase == "test"), index]).spawn(3)
    init, perturb, policy = map(np.random.default_rng, streams)
    x, before, context, scale = prepare(init)
    diagnosis, band = context[0], context[1]
    noise = perturb.standard_normal((HORIZON, 2))
    if diagnosis == "none":
        choices = {p: "hold" for p in POLICIES}
    elif phase == "train":
        choices = {"explore": history.explore(context, policy)}
    else:
        choices = {a: a for a in ACTIONS}
        choices.update(random=str(policy.choice(ACTIONS)), pooled=history.choose(),
                       threshold="hold" if band == "low" else "hot",
                       plateau="hold" if diagnosis == "Plateau" else "hot",
                       kairos=history.choose(context))
    outcomes = {}
    for a in dict.fromkeys(choices.values()):
        outcomes[a] = Event(phase, index, diagnosis, band, a, before,
                            rollout(x, diagnosis, a, noise, scale))
    if phase == "train":
        event = next(iter(outcomes.values()))
        if diagnosis != "none":
            history.observe(event)
        return {"explore": event}
    return {p: outcomes[a] for p, a in choices.items()}


def experiment(seed=2027, train=240, test=160):
    history = History()
    training = [trial(seed, "train", i, history) for i in range(train)]
    testing = [trial(seed, "test", i, history) for i in range(test)]
    return history, training, testing


def paired(testing, baseline, seed):
    """Positive difference favors KAIROS. Conditional on this training run."""
    delta = np.array([r[baseline].after - r["kairos"].after for r in testing])
    rng = np.random.default_rng([seed, 2])
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    low, high = np.quantile(means, [0.025, 0.975])
    return delta.mean(), low, high


def report(history, testing, seed):
    print("Diagnosis / band | n | mean signed gain by action | choice")
    for context, evidence in sorted(history.local.items()):
        n = sum(map(len, evidence.values()))
        gains = " ".join(f"{a}={np.mean(evidence[a]):+.3f}" if a in evidence
                         else f"{a}=NA" for a in ACTIONS)
        print(*context, "|", n, "|", gains, "|", history.choose(context))
    print("Pooled choice:", history.choose())
    means = {p: np.mean([r[p].after for r in testing]) for p in POLICIES}
    print("Held-out terminal Ackley loss (lower is better)")
    print(" ".join(f"{p}={means[p]:.4f}" for p in ACTIONS))
    print(" ".join(f"{p}={means[p]:.4f}" for p in POLICIES[4:]))
    for base in ("pooled", "threshold", "plateau"):
        gain, lo, hi = paired(testing, base, seed)
        print(f"{base} - kairos: {gain:+.4f}  paired bootstrap 95% [{lo:+.4f}, {hi:+.4f}]")


def save_trace(path, rows, seed):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "policy", *Event.__annotations__, "gain"],
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for policy, event in row.items():
                writer.writerow(dict(seed=seed, policy=policy, **asdict(event), gain=event.gain))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--train", type=int, default=240)
    parser.add_argument("--test", type=int, default=160)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.train < 0 or args.test < 2:
        parser.error("require seed >= 0, train >= 0 and test >= 2")
    print(f"seed={args.seed} train={args.train} test={args.test}")
    history, training, testing = experiment(args.seed, args.train, args.test)
    report(history, testing, args.seed)
    if args.csv:
        save_trace(args.csv, training + testing, args.seed)


if __name__ == "__main__":
    main()
