"""KAIROS
Retrospective Calibration Optimization

Loss-only amplitude estimation.
No ground-truth amplitude labels are supplied
to the estimated policy.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ============================================================
# Module loader
# ============================================================

def load_module(relative_path):
    path = Path(__file__).resolve().parents[1] / relative_path

    spec = importlib.util.spec_from_file_location(
        path.stem,
        path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


usd = load_module("usd/usd.py")
ite = load_module("insight-tunneling/ite.py")


# ============================================================
# Configuration
# ============================================================

ACTIONS = (
    "hold",
    "usd",
    "warm",
    "hot"
)

POLICIES = (
    "plateau",
    "pooled",
    "blind",
    "estimated",
    "oracle",
    "simple"
)

TEMPERATURE = {
    "warm": 0.4,
    "hot": 1.2
}

LR = 0.02

WARMUP = 60
HORIZON = 80

BURST = 40
COOL = 15


# ============================================================
# Event memory
# ============================================================

@dataclass(frozen=True)
class Event:

    phase: str
    trial: int
    diagnosis: str
    band: str
    action: str
    before: float
    after: float
    amp: str

    @property
    def gain(self):
        return self.before - self.after

    @property
    def context(self):
        return (
            self.diagnosis,
            self.band,
            self.amp
        )


# ============================================================
# KAIROS history
# ============================================================

class History:

    def __init__(self):

        self.local = defaultdict(
            lambda: defaultdict(list)
        )

        self.total = defaultdict(list)

        self.pending = defaultdict(list)

        self.events = []

    def explore(self, context, rng):

        block = self.pending[context]

        if not block:
            block.extend(
                rng.permutation(ACTIONS).tolist()
            )

        return block.pop()

    def observe(self, event):

        if event.phase != "train":
            raise ValueError(
                "Test data cannot enter history"
            )

        if event.diagnosis == "none":
            raise ValueError(
                "Undiagnosed event"
            )

        context = event.context

        self.local[context][event.action].append(
            event.gain
        )

        self.total[event.action].append(
            event.gain
        )

        self.events.append(event)

    def choose(self, context=None):

        evidence = self.local.get(context, {})

        if not all(
            evidence.get(a)
            for a in ACTIONS
        ):
            evidence = self.total

        if not all(
            evidence.get(a)
            for a in ACTIONS
        ):
            return "hold"

        return max(
            ACTIONS,
            key=lambda a: np.mean(evidence[a])
        )

    def confidence(self, context):

        evidence = self.local.get(context, {})

        return {
            action: len(evidence.get(action, []))
            for action in ACTIONS
        }


# ============================================================
# Amplitude estimator
#
# Uses only pre-intervention loss observations.
#
# J = median |L(t) - L(t-2)|
#
# Lag two suppresses alternating oscillations.
# ============================================================

class AmplitudeEstimator:

    def __init__(self):

        self.thresholds = {}

    @staticmethod
    def features(losses):

        y = np.asarray(
            losses,
            dtype=float
        )[-30:]

        if len(y) < 3:
            raise ValueError(
                "Insufficient observations"
            )

        if not np.isfinite(y).all():
            raise ValueError(
                "Non-finite observations"
            )

        low = bool(
            np.median(y) < 3.0
        )

        jitter = float(
            np.median(
                np.abs(
                    y[2:] - y[:-2]
                )
            )
        )

        return low, jitter

    def fit(self, samples):

        groups = defaultdict(list)

        for low, jitter in samples:

            groups[low].append(jitter)

        self.thresholds = {
            key: float(np.median(values))
            for key, values in groups.items()
        }

        return self

    def predict(self, sample):

        low, jitter = sample

        threshold = self.thresholds.get(
            low,
            np.inf
        )

        if jitter > threshold:
            return "wild"

        return "calm"


# ============================================================
# Trial state
# ============================================================

@dataclass
class Trial:

    x: np.ndarray

    before: float

    diagnosis: str

    band: str

    truth: str

    scale: float

    signal: tuple

    noise: np.ndarray

    rng: np.random.Generator

    def loss(self, action):

        return rollout(
            self.x,
            self.diagnosis,
            action,
            self.noise,
            self.scale
        )


# ============================================================
# Environment
#
# T = 0
# Original deterministic warmup.
#
# T > 0
# Observable amplitude environment.
# ============================================================

def prepare(
    rng,
    warmup_rng,
    warmup_temp=0.0
):

    if warmup_temp < 0:
        raise ValueError(
            "Temperature must be nonnegative"
        )

    amp = (
        "wild"
        if rng.random() < 0.5
        else "calm"
    )

    scale = (
        2.0
        if amp == "wild"
        else 0.5
    )

    radius = (
        0.4
        if rng.random() < 0.25
        else 4.0
    )

    x = rng.uniform(
        -radius,
        radius,
        size=2
    )

    monitor = usd.USD(
        lr=LR,
        window=25
    )

    g = usd.ackley_grad(x)

    for _ in range(WARMUP):

        x = x - LR * g

        if warmup_temp > 0:

            noise = warmup_rng.standard_normal(2)

            x += (
                np.sqrt(
                    2 * LR * warmup_temp
                )
                * scale
                * noise
            )

        g = usd.ackley_grad(x)

        loss = usd.ackley(x)

        monitor.losses.append(loss)

        monitor.grad_norms.append(
            float(np.linalg.norm(g))
        )

        monitor.positions.append(
            x.copy()
        )

    diagnosis = (
        monitor._diagnose()
        or "none"
    )

    before = usd.ackley(x)

    band = (
        "low"
        if before < 3.0
        else "high"
    )

    signal = AmplitudeEstimator.features(
        monitor.losses
    )

    return (
        x,
        before,
        diagnosis,
        band,
        amp,
        scale,
        signal
    )


# ============================================================
# Intervention
# USD + Insight Tunneling Equation
# ============================================================

def rollout(
    start,
    diagnosis,
    action,
    noise,
    scale=1.0
):

    if action not in ACTIONS:
        raise ValueError("Unknown action")

    if diagnosis == "none" and action != "hold":
        raise ValueError(
            "Intervention without diagnosis"
        )

    x = start.copy()

    lr = LR

    schedule = ite.SurrenderModule(
        t_base=0.0,
        t_hot=TEMPERATURE.get(action, 0.0),
        burst=BURST,
        cool=COOL
    )

    if action in TEMPERATURE:

        schedule.trigger()

    for t, z in enumerate(noise):

        g = usd.ackley_grad(x)

        if t == 0 and action == "usd":

            if diagnosis == "Oscillation":

                lr /= 2.0

            elif diagnosis == "Plateau":

                lr *= 2.0

            elif diagnosis == "Deep Local Minimum":

                x += 0.5 * z

            elif diagnosis == "Saddle Point":

                direction = g / (
                    np.linalg.norm(g)
                    + 1e-12
                )

                x += (
                    0.3 * direction
                    + 0.1 * z
                )

            else:

                raise ValueError(
                    "Unknown diagnosis"
                )

        temperature = schedule.temperature()

        x = (
            x
            - lr * g
            + np.sqrt(
                2.0 * lr * temperature
            )
            * z
            * scale
        )

    return usd.ackley(x)


# ============================================================
# Independent random streams
# ============================================================

def draw(
    seed,
    test,
    index,
    warmup_temp
):

    streams = np.random.SeedSequence(
        [
            seed,
            int(test),
            index
        ]
    ).spawn(4)

    init, perturb, policy, warmup = map(
        np.random.default_rng,
        streams
    )

    (
        x,
        before,
        diagnosis,
        band,
        truth,
        scale,
        signal
    ) = prepare(
        init,
        warmup,
        warmup_temp
    )

    noise = perturb.standard_normal(
        (HORIZON, 2)
    )

    return Trial(
        x=x,
        before=before,
        diagnosis=diagnosis,
        band=band,
        truth=truth,
        scale=scale,
        signal=signal,
        noise=noise,
        rng=policy
    )


# ============================================================
# Training
# ============================================================

def train_history(
    trials,
    estimator
):

    tables = {
        "blind": History(),
        "estimated": History(),
        "oracle": History()
    }

    log = []

    for i, trial in enumerate(trials):

        diagnosis = trial.diagnosis

        band = trial.band

        guess = estimator.predict(
            trial.signal
        )

        if diagnosis == "none":

            action = "hold"

        else:

            action = tables["blind"].explore(
                (diagnosis, band),
                trial.rng
            )

        after = trial.loss(action)

        if diagnosis != "none":

            labels = {
                "blind": "*",
                "estimated": guess,
                "oracle": trial.truth
            }

            for name, label in labels.items():

                event = Event(
                    phase="train",
                    trial=i,
                    diagnosis=diagnosis,
                    band=band,
                    action=action,
                    before=trial.before,
                    after=after,
                    amp=label
                )

                tables[name].observe(event)

        log.append([
            "train",
            i,
            diagnosis,
            band,
            trial.truth,
            guess,
            trial.signal[0],
            trial.signal[1],
            trial.before,
            "explore",
            action,
            after
        ])

    return tables, log


# ============================================================
# Policy selection
# ============================================================

def choose_actions(
    trial,
    tables,
    estimator
):

    diagnosis = trial.diagnosis

    band = trial.band

    guess = estimator.predict(
        trial.signal
    )

    if diagnosis == "none":

        return (
            dict.fromkeys(
                POLICIES,
                "hold"
            ),
            guess
        )

    choices = {

        # Fixed diagnosis rule

        "plateau": (
            "hold"
            if diagnosis == "Plateau"
            else "hot"
        ),

        # Global historical average

        "pooled": (
            tables["blind"].choose()
        ),

        # History without amplitude

        "blind": (
            tables["blind"].choose(
                (
                    diagnosis,
                    band,
                    "*"
                )
            )
        ),

        # KAIROS using estimated amplitude

        "estimated": (
            tables["estimated"].choose(
                (
                    diagnosis,
                    band,
                    guess
                )
            )
        ),

        # Reference policy with true amplitude

        "oracle": (
            tables["oracle"].choose(
                (
                    diagnosis,
                    band,
                    trial.truth
                )
            )
        ),

        # Fixed rule using the same estimated information

        "simple": (
            "hold"
            if diagnosis == "Plateau"
            else (
                "warm"
                if guess == "wild"
                else "hot"
            )
        )
    }

    return choices, guess


# ============================================================
# Evaluation
# ============================================================

def evaluate(
    seed,
    warmup_temp,
    ntest,
    tables,
    estimator
):

    values = []

    labels = []

    log = []

    for i in range(ntest):

        trial = draw(
            seed,
            True,
            i,
            warmup_temp
        )

        choices, guess = choose_actions(
            trial,
            tables,
            estimator
        )

        labels.append(
            (trial.truth, guess)
        )

        outcomes = {
            action: trial.loss(action)
            for action in dict.fromkeys(
                choices.values()
            )
        }

        values.append([
            outcomes[choices[p]]
            for p in POLICIES
        ])

        for policy, action in choices.items():

            log.append([
                "test",
                i,
                trial.diagnosis,
                trial.band,
                trial.truth,
                guess,
                trial.signal[0],
                trial.signal[1],
                trial.before,
                policy,
                action,
                outcomes[action]
            ])

    truth, guessed = np.array(labels).T

    accuracy = np.mean(
        truth == guessed
    )

    recall = [

        np.mean(
            guessed[truth == c] == c
        )

        for c in ("calm", "wild")

        if np.any(truth == c)
    ]

    balanced_accuracy = np.mean(recall)

    mean_losses = np.mean(
        values,
        axis=0
    )

    return (
        accuracy,
        balanced_accuracy,
        mean_losses,
        log
    )


# ============================================================
# CSV logging
# ============================================================

def save_trace(
    path,
    log
):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "phase",
            "trial",
            "diagnosis",
            "band",
            "truth",
            "guess",
            "low",
            "jitter",
            "before",
            "policy",
            "action",
            "after"
        ])

        writer.writerows(log)


# ============================================================
# Single experiment
# ============================================================

def run(job):

    (
        seed,
        warmup_temp,
        ntrain,
        ntest,
        out
    ) = job

    training_trials = [

        draw(
            seed,
            False,
            i,
            warmup_temp
        )

        for i in range(ntrain)
    ]

    estimator = AmplitudeEstimator()

    estimator.fit(
        trial.signal
        for trial in training_trials
    )

    tables, train_log = train_history(
        training_trials,
        estimator
    )

    (
        accuracy,
        balanced_accuracy,
        mean_losses,
        test_log
    ) = evaluate(
        seed,
        warmup_temp,
        ntest,
        tables,
        estimator
    )

    if out:

        path = out / (
            f"trace-{warmup_temp}-{seed}.csv"
        )

        save_trace(
            path,
            train_log + test_log
        )

    return [
        seed,
        warmup_temp,
        accuracy,
        balanced_accuracy,
        *mean_losses
    ]


# ============================================================
# Paired bootstrap
# ============================================================

def summary(rows):

    temperatures = sorted(
        set(row[1] for row in rows)
    )

    for temp in temperatures:

        data = np.array([

            row[2:]

            for row in rows

            if row[1] == temp
        ])

        print()
        print("=" * 60)

        print(
            f"Temperature = {temp}"
        )

        print(
            f"Seeds = {len(data)}"
        )

        print(
            f"Accuracy = {data[:, 0].mean():.4f}"
        )

        print(
            f"Balanced accuracy = "
            f"{data[:, 1].mean():.4f}"
        )

        print("=" * 60)

        rng = np.random.default_rng(42)

        indices = rng.integers(
            len(data),
            size=(10000, len(data))
        )

        estimated_index = (
            2 + POLICIES.index("estimated")
        )

        estimated = data[:, estimated_index]

        for name, column in zip(
            POLICIES,
            data[:, 2:].T
        ):

            delta = column - estimated

            bootstrap_means = (
                delta[indices].mean(axis=1)
            )

            low, high = np.quantile(
                bootstrap_means,
                [0.025, 0.975]
            )

            wins = int(
                np.sum(delta > 1e-10)
            )

            losses = int(
                np.sum(delta < -1e-10)
            )

            ties = (
                len(delta)
                - wins
                - losses
            )

            print(
                f"{name:12} "
                f"loss={column.mean():.5f} "
                f"gain={delta.mean():+.5f} "
                f"95%=[{low:+.5f}, {high:+.5f}] "
                f"W/T/L={wins}/{ties}/{losses}"
            )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1
    )

    parser.add_argument(
        "--start",
        type=int,
        default=2100
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=12
    )

    parser.add_argument(
        "--train",
        type=int,
        default=240
    )

    parser.add_argument(
        "--test",
        type=int,
        default=160
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if (
        min(
            args.workers,
            args.seeds,
            args.train,
            args.test
        ) < 1
        or args.start < 0
    ):

        parser.error(
            "Invalid experiment configuration"
        )

    if args.out:

        args.out.mkdir(
            parents=True,
            exist_ok=True
        )

    jobs = [

        (
            seed,
            temp,
            args.train,
            args.test,
            args.out
        )

        for seed in range(
            args.start,
            args.start + args.seeds
        )

        for temp in (
            0.0,
            0.001
        )
    ]

    if args.workers == 1:

        rows = [
            run(job)
            for job in jobs
        ]

    else:

        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as pool:

            rows = list(
                pool.map(run, jobs)
            )

    if args.out:

        with (
            args.out / "means.csv"
        ).open(
            "w",
            encoding="utf-8",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "seed",
                "temperature",
                "accuracy",
                "balanced_accuracy",
                *POLICIES
            ])

            writer.writerows(rows)

    summary(rows)


if __name__ == "__main__":
    main()
