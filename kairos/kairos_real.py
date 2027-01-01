"""Five sequential recovery decisions in real supervised training.

Put this file next to kairos_seq.py at 8061583.
Requires numpy, scikit-learn.

python kairos/kairos_real.py --out study --workers 4 --stage late

python kairos/kairos_real.py --stage late \
    --out reuse \
    --history study/history.json \
    --csv data.csv

Single model: add --fit to a --csv job.
Use a fresh --out for each call.

Inference:
--csv features.csv --predict reuse/model.npz --out predictions

Use independent rows, e.g. no repeated subjects
or temporal dependencies.

CSV format: header, finite numeric columns,
categorical target in final column.

For a new task, use a fresh directory.
Never tune on the reported test set.
"""

from __future__ import annotations

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS"
):
    os.environ[var] = "1"

import argparse
import csv
import json
import math
import time

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sklearn

from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split

from kairos_seq import (
    UCBAgent,
    ACTIONS,
    DECISIONS
)

from kairos_estimated import (
    History,
    AmplitudeEstimator,
    Event
)


# ============================================================
# Configuration
# ============================================================

assert tuple(ACTIONS) == (
    "hold",
    "usd",
    "warm",
    "hot"
)

assert DECISIONS == 5

POLICIES = (
    "simple",
    "estimated",
    "ucb",
    "blind",
    "pooled",
    "keep",
    "reduce",
    "increase",
    "rollback",
    "delayed"
)

WORKERS = 1

D = 32
W = 60
S = 40
B = 32

SPLIT = 8061583

CONFIG = dict(
    version=1,
    hidden=D,
    warmup=W,
    segment=S,
    batch=B,
    decisions=DECISIONS,
    split=SPLIT,
    actions=list(ACTIONS)
)

TRAIN_SEEDS = range(3500, 3596)
TEST_SEEDS = range(4100, 4164)


def configure(stage):

    global W, S, TRAIN_SEEDS, TEST_SEEDS

    if stage == "late":

        W = 1200
        S = 120

        TRAIN_SEEDS = range(4500, 4596)
        TEST_SEEDS = range(5100, 5164)

    elif stage == "early":

        W = 60
        S = 40

        TRAIN_SEEDS = range(3500, 3596)
        TEST_SEEDS = range(4100, 4164)

    else:

        raise ValueError(stage)

    CONFIG.update(
        warmup=W,
        segment=S
    )


# ============================================================
# Real datasets
# ============================================================

def dataset(name, with_transform=False):

    if name == "digits":

        x, y = load_digits(
            return_X_y=True
        )

    elif name == "wine":

        x, y = load_wine(
            return_X_y=True
        )

    else:

        with Path(name).open(
            encoding="utf-8-sig",
            newline=""
        ) as f:

            it = csv.reader(f)

            header = next(it)

            a = np.asarray(list(it))

        if (
            a.ndim != 2
            or a.shape[1] != len(header)
            or len(header) < 2
            or len(set(header)) != len(header)
        ):

            raise ValueError(
                "Expected unique feature names "
                "and a target column"
            )

        if any(
            not target.strip()
            for target in a[:, -1]
        ):

            raise ValueError(
                "Missing class labels"
            )

        x = a[:, :-1].astype(float)

        labels, y = np.unique(
            a[:, -1],
            return_inverse=True
        )

    if (
        not np.isfinite(x).all()
        or len(np.unique(y)) < 2
    ):

        raise ValueError(
            "Need finite numeric features "
            "and at least two classes"
        )

    idx = np.arange(len(y))

    dev, test = train_test_split(
        idx,
        test_size=0.2,
        stratify=y,
        random_state=SPLIT
    )

    train, val = train_test_split(
        dev,
        test_size=0.25,
        stratify=y[dev],
        random_state=SPLIT + 1
    )

    if any(
        len(np.unique(y[j])) != len(np.unique(y))
        for j in (train, val, test)
    ):

        raise ValueError(
            "Not enough samples of each class "
            "for stratified splitting"
        )

    mu = x[train].mean(0)
    sd = x[train].std(0)

    x = (
        (x - mu)
        / np.where(sd > 1e-12, sd, 1.0)
    )

    splits = (
        (
            (x[train], y[train]),
            (x[val], y[val])
        ),
        (x[test], y[test]),
        (train, val, test)
    )

    if with_transform:

        return (
            *splits,
            (
                header[:-1],
                labels,
                mu,
                np.where(sd > 1e-12, sd, 1.0)
            )
        )

    return splits


# ============================================================
# Neural network
# ============================================================

def forward(params, x):

    u, b, v, c = params

    h = np.tanh(
        x @ u + b
    )

    logits = h @ v + c

    logits -= logits.max(
        axis=1,
        keepdims=True
    )

    logp = logits - np.log(
        np.exp(logits).sum(
            axis=1,
            keepdims=True
        )
    )

    return h, logp


def nll(params, data):

    x, y = data

    z = forward(params, x)[1]

    return -z[
        np.arange(len(y)),
        y
    ]


def update(params, x, y, lr):

    h, logp = forward(
        params,
        x
    )

    err = np.exp(logp)

    err[
        np.arange(len(y)),
        y
    ] -= 1

    err /= len(y)

    dh = (
        err @ params[2].T
    ) * (
        1 - h * h
    )

    grads = (
        x.T @ dh,
        dh.sum(0),
        h.T @ err,
        err.sum(0)
    )

    return tuple(
        p - lr * g
        for p, g in zip(params, grads)
    )


# ============================================================
# Stagnation diagnosis
# ============================================================

def diagnose(losses, scale):

    a = np.asarray(
        losses[-16:]
    )

    old = np.median(a[:8])
    new = np.median(a[8:])

    if new < 0.99 * old:

        diagnosis = "progress"

    elif new > 1.05 * old:

        diagnosis = "regress"

    else:

        diagnosis = "stalled"

    band = (
        "low"
        if a[-1] < 0.10 * scale
        else "high"
    )

    return diagnosis, band


# ============================================================
# Policy selection
# ============================================================

def choose(name, context, tables):

    diagnosis, band, guess = context

    if (
        diagnosis == "progress"
        or name == "keep"
    ):

        return "hold"

    if name == "simple":

        if diagnosis == "regress":

            return (
                "hot"
                if guess == "wild"
                else "usd"
            )

        if band == "low":

            return (
                "usd"
                if guess == "wild"
                else "hold"
            )

        return (
            "usd"
            if guess == "wild"
            else "warm"
        )

    if name == "reduce":

        return "usd"

    if name == "increase":

        return "warm"

    if name == "rollback":

        return "hot"

    if name in (
        "estimated",
        "delayed"
    ):

        return tables[name].choose(
            context
        )

    if name == "ucb":

        return UCBAgent(
            tables["estimated"]
        ).choose(context)

    if name == "blind":

        return tables["blind"].choose(
            (
                diagnosis,
                band,
                "*"
            )
        )

    if name == "pooled":

        return tables["estimated"].choose()

    raise ValueError(name)


# ============================================================
# Intervention
#
# hold : keep learning rate
# usd  : halve learning rate
# warm : double learning rate
# hot  : restore best checkpoint and reduce learning rate
# ============================================================

def transition(params, best, lr, action):

    if action == "hot":

        params = best
        lr *= 0.25

    elif action == "warm":

        lr *= 2.0

    elif action == "usd":

        lr *= 0.5

    elif action != "hold":

        raise ValueError(action)

    lr = min(
        0.8,
        max(0.001, lr)
    )

    return params, lr


# ============================================================
# Sequential training
# ============================================================

def fit_one(
    dev,
    seed,
    name,
    tables=None,
    estimator=None,
    shared=None
):

    (x, y), val = dev

    streams = np.random.SeedSequence(
        seed
    ).spawn(3)

    rng, batches, explore = [

        np.random.default_rng(s)

        for s in streams
    ]

    c = int(y.max()) + 1

    scale = math.log(c)

    params = (

        rng.normal(
            size=(x.shape[1], D)
        ) / np.sqrt(x.shape[1]),

        np.zeros(D),

        rng.normal(
            size=(D, c)
        ) / np.sqrt(D),

        np.zeros(c)
    )

    order = batches.integers(
        len(x),
        size=(
            W + DECISIONS * S,
            B
        )
    )

    best = params
    best_loss = math.inf

    lr = 0.1

    trace = []
    log = []

    def advance(start, end):

        nonlocal params
        nonlocal best
        nonlocal best_loss

        for j in range(start, end):

            ix = order[j]

            params = update(
                params,
                x[ix],
                y[ix],
                lr
            )

            if (j + 1) % 2 == 0:

                score = float(
                    nll(params, val).mean()
                )

                if not math.isfinite(score):

                    raise FloatingPointError(
                        "Nonfinite validation loss"
                    )

                trace.append(score)

                if score < best_loss:

                    best = params
                    best_loss = score

    # Reuse the deterministic warmup prefix.

    if (
        shared is not None
        and "warmup" in shared
    ):

        (
            params,
            best,
            best_loss,
            prefix
        ) = shared["warmup"]

        trace = list(prefix)

    else:

        advance(0, W)

        if shared is not None:

            shared["warmup"] = (
                params,
                best,
                best_loss,
                tuple(trace)
            )

    # Normalize by the uniform-class baseline.

    signal = AmplitudeEstimator.features(
        30 * np.asarray(trace) / scale
    )

    if name == "signal":

        return signal

    guess = estimator.predict(signal)

    for step in range(DECISIONS):

        diagnosis, band = diagnose(
            trace,
            scale
        )

        context = (
            diagnosis,
            band,
            guess
        )

        before = trace[-1]

        old_lr = lr

        if name == "explore":

            if diagnosis == "progress":

                action = "hold"

            else:

                action = tables["blind"].explore(
                    (
                        diagnosis,
                        band
                    ),
                    explore
                )

        else:

            action = choose(
                name,
                context,
                tables
            )

        params, lr = transition(
            params,
            best,
            lr,
            action
        )

        start = W + step * S

        advance(
            start,
            start + S
        )

        after = trace[-1]

        log.append([

            seed,

            name,

            step + 1,

            diagnosis,

            band,

            guess,

            action,

            old_lr,

            lr,

            before,

            after
        ])

        if (
            name == "explore"
            and diagnosis != "progress"
        ):

            for key, amp in [

                ("estimated", guess),

                ("blind", "*")

            ]:

                event = Event(
                    "train",
                    seed,
                    diagnosis,
                    band,
                    action,
                    before / scale,
                    after / scale,
                    amp
                )

                tables[key].observe(event)

    return params, log


# ============================================================
# Historical calibration
# ============================================================

def calibrate(dev, seeds):

    if WORKERS == 1:

        signals = [

            fit_one(
                dev,
                s,
                "signal"
            )

            for s in seeds
        ]

    else:

        with ProcessPoolExecutor(

            max_workers=min(
                WORKERS,
                len(seeds)
            ),

            initializer=configure,

            initargs=(
                "late"
                if W == 1200
                else "early",
            )

        ) as pool:

            signals = list(

                pool.map(

                    fit_one,

                    [dev] * len(seeds),

                    seeds,

                    ["signal"] * len(seeds)

                )
            )

    estimator = AmplitudeEstimator().fit(
        signals
    )

    tables = {

        key: History()

        for key in (
            "estimated",
            "blind"
        )
    }

    logs = []

    for seed in seeds:

        _, trial_log = fit_one(
            dev,
            seed,
            "explore",
            tables,
            estimator
        )

        logs.extend(trial_log)

    history = dict(

        config=CONFIG,

        source="digits",

        seeds=list(seeds),

        terminal={

            str(row[0]): (
                row[-1] / math.log(10)
            )

            for row in logs

            if row[2] == DECISIONS
        },

        thresholds=[

            [bool(band), value]

            for band, value
            in estimator.thresholds.items()
        ],

        observations=[

            vars(event)

            for event
            in tables["estimated"].events
        ]
    )

    return history, logs


# ============================================================
# Restore memory
#
# Immediate reward:
# R(t) = L(t) - L(t+1)
#
# Delayed reward:
# R(t) = L(t) - L(T)
# ============================================================

def restore(history):

    if history["config"] != CONFIG:

        raise ValueError(
            "History and training "
            "configuration differ"
        )

    estimator = AmplitudeEstimator()

    estimator.thresholds = dict(
        history["thresholds"]
    )

    tables = {

        "estimated": History(),

        "blind": History(),

        "delayed": History()
    }

    for row in history["observations"]:

        # Immediate reward

        tables["estimated"].observe(
            Event(**row)
        )

        # History without amplitude information

        tables["blind"].observe(

            Event(
                **{
                    **row,
                    "amp": "*"
                }
            )
        )

        # Exploratory Monte Carlo return.
        # Later calibration moves were random.

        end = history["terminal"][
            str(row["trial"])
        ]

        tables["delayed"].observe(

            Event(
                **{
                    **row,
                    "after": end
                }
            )
        )

    return tables, estimator


# ============================================================
# Evaluation
# ============================================================

def evaluate(job):

    dev, test, seed, history = job

    tables, estimator = restore(
        history
    )

    models = []
    logs = []

    shared = {}

    for name in POLICIES:

        params, rows = fit_one(

            dev,

            seed,

            name,

            tables,

            estimator,

            shared
        )

        models.append(params)

        logs.extend(rows)

    # Test data is accessed only after training.

    losses = np.stack([

        nll(params, test)

        for params in models
    ])

    correct = np.stack([

        forward(
            params,
            test[0]
        )[1].argmax(1) == test[1]

        for params in models
    ])

    return losses, correct, logs


# ============================================================
# CSV output
# ============================================================

def write(path, header, rows):

    with path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(header)

        writer.writerows(rows)


LOG_HEADER = [

    "seed",

    "policy",

    "decision",

    "diagnosis",

    "band",

    "estimate",

    "action",

    "old_lr",

    "lr",

    "val_before",

    "val_after"
]


# ============================================================
# Statistical comparison
# ============================================================

def report(tag, results, out):

    loss = np.stack([

        row[0]

        for row in results
    ])

    ok = np.stack([

        row[1]

        for row in results
    ])

    logs = [

        row

        for result in results

        for row in result[2]
    ]

    write(

        out / f"{tag}-decisions.csv",

        LOG_HEADER,

        logs
    )

    write(

        out / f"{tag}-paired.csv",

        [
            "seed",
            "policy",
            "loss",
            "accuracy"
        ],

        (

            [
                seed,
                policy,
                loss[i, j].mean(),
                ok[i, j].mean()
            ]

            for i, seed in enumerate(
                TEST_SEEDS
            )

            for j, policy in enumerate(
                POLICIES
            )
        )
    )

    np.savez_compressed(

        out / f"{tag}-test.npz",

        policies=POLICIES,

        seeds=list(TEST_SEEDS),

        loss=loss,

        correct=ok
    )

    rng = np.random.default_rng(42)

    idx = rng.integers(

        len(results),

        size=(
            10000,
            len(results)
        )
    )

    reference = loss[
        :,
        POLICIES.index("estimated")
    ]

    rows = []

    for j, name in enumerate(POLICIES):

        delta = loss[:, j] - reference

        differences = delta.mean(1)

        low, high = np.quantile(

            differences[idx].mean(1),

            [0.025, 0.975]
        )

        wins = int(
            (differences > 1e-10).sum()
        )

        losses = int(
            (differences < -1e-10).sum()
        )

        ties = (
            len(differences)
            - wins
            - losses
        )

        rows.append([

            tag,

            name,

            loss[:, j].mean(),

            ok[:, j].mean(),

            differences.mean(),

            low,

            high,

            wins,

            ties,

            losses
        ])

        print(

            f"{tag:8} "

            f"{name:10} "

            f"loss={loss[:, j].mean():.6f} "

            f"accuracy={ok[:, j].mean():.4f} "

            f"delta={differences.mean():+.6f} "

            f"[{low:+.6f},{high:+.6f}] "

            f"{wins}/{ties}/{losses}"
        )

    return rows


# ============================================================
# Training on user-provided CSV
# ============================================================

def train_csv(
    source,
    history,
    out,
    seed,
    policy
):

    (
        dev,
        test,
        _,
        preprocessing
    ) = dataset(
        source,
        with_transform=True
    )

    tables, estimator = restore(
        history
    )

    params, decisions = fit_one(

        dev,

        seed,

        policy,

        tables,

        estimator
    )

    (
        columns,
        labels,
        mu,
        sd
    ) = preprocessing

    write(

        out / "decisions.csv",

        LOG_HEADER,

        decisions
    )

    np.savez(

        out / "model.npz",

        **dict(

            zip(

                ("u", "b", "v", "c"),

                params
            )
        ),

        mu=mu,

        sd=sd,

        columns=columns,

        labels=labels
    )

    z = forward(
        params,
        test[0]
    )[1]

    metrics = dict(

        seed=seed,

        policy=policy,

        rows=len(z),

        loss=float(
            nll(params, test).mean()
        ),

        accuracy=float(

            np.mean(

                z.argmax(1)
                == test[1]
            )
        )
    )

    (
        out / "metrics.json"

    ).write_text(

        json.dumps(
            metrics,
            indent=2
        )
    )

    print(metrics)


# ============================================================
# Prediction
# ============================================================

def predict_csv(
    source,
    model,
    out
):

    with np.load(
        model,
        allow_pickle=False
    ) as m:

        with source.open(

            encoding="utf-8-sig",

            newline=""

        ) as f:

            rows = csv.reader(f)

            if next(rows) != m["columns"].tolist():

                raise ValueError(

                    "Feature header/order "
                    "differs from fitted model"
                )

            x = np.asarray(
                list(rows),
                dtype=float
            )

        if (

            x.ndim != 2

            or x.shape[1] != len(m["columns"])

            or not np.isfinite(x).all()

        ):

            raise ValueError(

                "Need finite numeric features"
            )

        params = tuple(

            m[key]

            for key in (
                "u",
                "b",
                "v",
                "c"
            )
        )

        prob = np.exp(

            forward(

                params,

                (
                    x - m["mu"]
                ) / m["sd"]

            )[1]
        )

        labels = m["labels"]

        write(

            out / "predictions.csv",

            [
                "row",
                "prediction",
                "probability"
            ],

            (

                [
                    i,
                    labels[p.argmax()],
                    p.max()
                ]

                for i, p in enumerate(
                    prob,
                    1
                )
            )
        )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--stage",
        choices=[
            "early",
            "late"
        ],
        default="early"
    )

    parser.add_argument(
        "--history",
        type=Path
    )

    parser.add_argument(
        "--csv",
        type=Path
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--fit",

        action="store_true",

        help="Fit one model on --csv and save model.npz"
    )

    group.add_argument(

        "--predict",

        type=Path,

        help="Model file for predictions on --csv"
    )

    parser.add_argument(

        "--policy",

        choices=POLICIES,

        default="estimated",

        help="Policy for --fit"
    )

    parser.add_argument(

        "--seed",

        type=int,

        default=6000,

        help="Single-model seed"
    )

    args = parser.parse_args()

    if (
        args.fit
        or args.predict
    ) and not args.csv:

        parser.error(
            "--fit/--predict require --csv"
        )

    global WORKERS

    WORKERS = args.workers

    configure(args.stage)

    if args.workers < 1:

        parser.error(
            "workers must be positive"
        )

    out = args.out

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    if args.predict:

        predict_csv(
            args.csv,
            args.predict,
            out
        )

        return

    t0 = time.perf_counter()

    if args.history:

        history = json.loads(

            args.history.read_text(
                encoding="utf8"
            )
        )

    else:

        history, logs = calibrate(

            dataset("digits")[0],

            TRAIN_SEEDS
        )

        write(

            out / "calibration.csv",

            LOG_HEADER,

            logs
        )

    restore(history)

    (
        out / "history.json"

    ).write_text(

        json.dumps(
            history,
            indent=1
        ),

        encoding="utf8"
    )

    stats = {

        "calibration_seconds": (
            time.perf_counter() - t0
        ),

        "numpy": np.__version__,

        "sklearn": sklearn.__version__,

        "workers": args.workers,

        "reused": bool(args.history)
    }

    if args.fit:

        train_csv(

            args.csv,

            history,

            out,

            args.seed,

            args.policy
        )

        return

    summary = []

    datasets = (

        [
            ("custom", args.csv)
        ]

        if args.csv

        else [

            ("digits", "digits"),

            ("wine", "wine")
        ]
    )

    for tag, source in datasets:

        dev, test, split = dataset(
            source
        )

        np.savez(

            out / f"{tag}-indices.npz",

            train=split[0],

            val=split[1],

            test=split[2]
        )

        stats[tag] = list(

            map(
                len,
                split
            )
        )

        jobs = [

            (
                dev,
                test,
                seed,
                history
            )

            for seed in TEST_SEEDS
        ]

        if args.workers == 1:

            results = list(

                map(
                    evaluate,
                    jobs
                )
            )

        else:

            with ProcessPoolExecutor(

                max_workers=args.workers,

                initializer=configure,

                initargs=(
                    args.stage,
                )

            ) as pool:

                results = list(

                    pool.map(
                        evaluate,
                        jobs
                    )
                )

        summary.extend(

            report(
                tag,
                results,
                out
            )
        )

    write(

        out / "KAIROS-real-results.csv",

        [
            "task",
            "policy",
            "loss",
            "accuracy",
            "delta",
            "lo95",
            "hi95",
            "estimated_wins",
            "ties",
            "estimated_losses"
        ],

        summary
    )

    stats["total_seconds"] = (
        time.perf_counter() - t0
    )

    (
        out / "run.json"

    ).write_text(

        json.dumps(
            stats,
            indent=2
        )
    )

    print(stats)


if __name__ == "__main__":
    main()
