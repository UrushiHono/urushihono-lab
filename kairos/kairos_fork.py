"""Counterfactual training for KAIROS.

Requires kairos_real.py, kairos_estimated.py,
and kairos_seq.py from commit e53a62e.

python kairos/kairos_fork.py --out forks --workers 6 --swap

python kairos/kairos_fork.py \
    --history forks/KAIROS-forks.json \
    --csv data.csv \
    --out transfer
"""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS"
):
    os.environ[key] = "1"

import argparse
import csv
import json
import math
import time

from pathlib import Path
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor

import kairos_real as base

from kairos_estimated import (
    AmplitudeEstimator,
    Event,
    History
)

from kairos_seq import UCBAgent


# ============================================================
# Configuration
# ============================================================

W = 1200
S = 120
N = 5
B = 32
H = 32

END = W + N * S

A = (
    "hold",
    "usd",
    "warm",
    "hot"
)

POLICIES = (
    "memory",
    "state",
    "rate",
    "short",
    "clock",
    "simple",
    "ucb",
    "keep",
    "reduce",
    "increase",
    "rollback"
)

FEATURES = [
    "stage",
    "normalized_loss",
    "drift",
    "jitter",
    "gap_from_best",
    "wild",
    "log2_lr",
    "prev_hold",
    "prev_half",
    "prev_double",
    "prev_restore",
    "streak",
    "last_change",
    "change_before_last"
]

METHODS = {
    "memory": (14, "end"),
    "state": (6, "end"),
    "rate": (7, "end"),
    "short": (14, "near"),
    "clock": (1, "end")
}

CFG = dict(
    version=1,
    features=FEATURES,
    actions=list(A),
    warmup=W,
    segment=S,
    decisions=N,
    batch=B,
    width=H,
    split=base.SPLIT
)

CAL = range(7100, 7196)

EVAL = range(8100, 8164)


# ============================================================
# Real datasets
# ============================================================

def data(task):

    if task != "iris":

        return base.dataset(task)

    x, y = load_iris(
        return_X_y=True
    )

    dev, te = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=base.SPLIT
    )

    tr, va = train_test_split(
        dev,
        test_size=0.25,
        stratify=y[dev],
        random_state=base.SPLIT + 1
    )

    x = (
        x - x[tr].mean(0)
    ) / np.maximum(
        x[tr].std(0),
        1e-12
    )

    return (
        (
            (x[tr], y[tr]),
            (x[va], y[va])
        ),
        (x[te], y[te]),
        (tr, va, te)
    )


# ============================================================
# Persistent state
# ============================================================

@dataclass(frozen=True)
class State:

    params: tuple

    best: tuple

    minimum: float

    lr: float

    trace: tuple

    previous: str = ""

    streak: int = 0

    last: float = 0.0

    older: float = 0.0


# ============================================================
# Initial state
# ============================================================

def initial(dev, seed):

    (x, y), _ = dev

    init, mb, explore = map(

        np.random.default_rng,

        np.random.SeedSequence(
            seed
        ).spawn(3)

    )

    c = int(y.max()) + 1

    p = (

        init.normal(
            size=(x.shape[1], H)
        ) / np.sqrt(x.shape[1]),

        np.zeros(H),

        init.normal(
            size=(H, c)
        ) / np.sqrt(H),

        np.zeros(c)
    )

    order = mb.integers(
        len(x),
        size=(END, B)
    )

    state = advance(

        dev,

        State(
            p,
            p,
            math.inf,
            0.1,
            ()
        ),

        order[:W],

        None
    )

    signal = AmplitudeEstimator.features(

        30 * np.asarray(state.trace)
        / math.log(c)
    )

    return (
        state,
        order,
        explore,
        signal,
        math.log(c)
    )


# ============================================================
# State transition
# ============================================================

def advance(dev, state, block, action):

    (x, y), val = dev

    p = state.params

    lr = state.lr

    if action is not None:

        p, lr = base.transition(

            p,

            state.best,

            lr,

            action
        )

    best = state.best

    minimum = state.minimum

    trace = list(
        state.trace[-30:]
    )

    for j, ix in enumerate(block):

        p = base.update(

            p,

            x[ix],

            y[ix],

            lr
        )

        if j % 2:

            loss = float(

                base.nll(
                    p,
                    val
                ).mean()
            )

            if not np.isfinite(loss):

                raise FloatingPointError(
                    "Nonfinite validation loss"
                )

            trace.append(loss)

            if loss < minimum:

                best = p

                minimum = loss

    if action is None:

        return State(

            p,

            best,

            minimum,

            lr,

            tuple(trace[-30:])
        )

    streak = (

        state.streak + 1

        if action == state.previous

        else 1
    )

    change = math.log(

        max(
            state.trace[-1],
            1e-12
        )

        /

        max(
            trace[-1],
            1e-12
        )
    )

    return State(

        p,

        best,

        minimum,

        lr,

        tuple(trace[-30:]),

        action,

        streak,

        change,

        state.last
    )


# ============================================================
# Memory representation
# ============================================================

def features(
    state,
    step,
    scale,
    wild
):

    y = np.asarray(
        state.trace
    )

    level = max(
        y[-1],
        1e-12
    )

    drift = float(

        np.median(y[-8:])

        /

        max(
            np.median(y[-16:-8]),
            1e-12
        )

        - 1
    )

    jitter = float(

        np.median(

            abs(
                y[2:] - y[:-2]
            )

        ) / level
    )

    return [

        step,

        level / scale,

        drift,

        jitter,

        (
            level - state.minimum
        ) / level,

        int(wild),

        math.log2(
            state.lr / 0.1
        ),

        *[
            int(state.previous == a)
            for a in A
        ],

        state.streak,

        state.last,

        state.older
    ]


# ============================================================
# Counterfactual branching
#
# Same checkpoint.
# Same minibatch sequence.
# Different intervention.
# Same terminal evaluation point.
# ============================================================

def fork_labels(
    dev,
    state,
    order,
    step
):

    start = W + step * S

    near = []

    end = []

    children = []

    for action in A:

        child = advance(

            dev,

            state,

            order[start:start + S],

            action
        )

        children.append(child)

        near.append(
            child.trace[-1]
        )

        p = child.params

        for ix in order[start + S:]:

            p = base.update(

                p,

                dev[0][0][ix],

                dev[0][1][ix],

                child.lr
            )

        end.append(

            float(

                base.nll(

                    p,

                    dev[1]

                ).mean()
            )
        )

    return (
        near,
        end,
        children
    )


# ============================================================
# Historical data collection
# ============================================================

def collect(job):

    dev, seed = job

    (
        state,
        order,
        rng,
        signal,
        scale
    ) = initial(
        dev,
        seed
    )

    rows = []

    cost = W

    for step in range(N):

        diagnosis, band = base.diagnose(

            state.trace,

            scale
        )

        start = W + step * S

        if diagnosis == "progress":

            state = advance(

                dev,

                state,

                order[start:start + S],

                "hold"
            )

            cost += S

            continue

        # Select the continuing branch before
        # observing counterfactual outcomes.

        pick = int(

            rng.integers(
                len(A)
            )
        )

        near, end, children = fork_labels(

            dev,

            state,

            order,

            step
        )

        rows.append(

            dict(

                seed=seed,

                diagnosis=diagnosis,

                band=band,

                scale=scale,

                selected=A[pick],

                x=features(

                    state,

                    step,

                    scale,

                    False
                ),

                near=near,

                end=end
            )
        )

        cost += len(A) * (
            END - start
        )

        state = children[pick]

    return (
        signal,
        rows,
        cost
    )


# ============================================================
# Learn amplitude thresholds
# ============================================================

def learn(jobs):

    estimator = AmplitudeEstimator().fit(

        [
            job[0]
            for job in jobs
        ]
    )

    rows = []

    for signal, path, _ in jobs:

        for row in path:

            row["x"][5] = int(

                estimator.predict(signal)
                == "wild"
            )

            rows.append(row)

    return dict(

        config=CFG,

        source="digits",

        seeds=list(CAL),

        thresholds=[

            [
                bool(band),
                float(value)
            ]

            for band, value
            in estimator.thresholds.items()
        ],

        updates=sum(
            job[2]
            for job in jobs
        ),

        rows=rows
    )


# ============================================================
# Restore historical models
#
# Counterfactual advantage:
#
# G(s,a) = log(
#     L_end(s,hold) / L_end(s,a)
# )
# ============================================================

def restore(history):

    if (

        history["config"] != CFG

        or not history["rows"]

    ):

        raise ValueError(
            "Incompatible or empty fork history"
        )

    estimator = AmplitudeEstimator()

    estimator.thresholds = dict(

        history["thresholds"]
    )

    x = np.asarray([

        row["x"]

        for row in history["rows"]
    ])

    models = {}

    for mode, (n, target) in METHODS.items():

        loss = np.asarray([

            row[target]

            for row in history["rows"]
        ])

        gains = np.log(

            np.maximum(

                loss[:, [0]],

                1e-12
            )

            /

            np.maximum(

                loss,

                1e-12
            )
        )

        models[mode] = ExtraTreesRegressor(

            n_estimators=48,

            min_samples_leaf=8,

            random_state=42,

            n_jobs=1

        ).fit(

            x[:, :n],

            gains
        )

    table = History()

    for row in history["rows"]:

        for action, value in zip(

            A,

            row["near"]
        ):

            table.observe(

                Event(

                    "train",

                    row["seed"],

                    row["diagnosis"],

                    row["band"],

                    action,

                    row["x"][1],

                    value / row["scale"],

                    (
                        "wild"
                        if row["x"][5]
                        else "calm"
                    )
                )
            )

    return (

        estimator,

        models,

        UCBAgent(table)
    )


# ============================================================
# Decision
# ============================================================

def choose(

    policy,

    state,

    step,

    scale,

    guess,

    models,

    ucb
):

    diagnosis, band = base.diagnose(

        state.trace,

        scale
    )

    if diagnosis == "progress":

        return "hold"

    if policy in METHODS:

        n = METHODS[policy][0]

        x = features(

            state,

            step,

            scale,

            guess == "wild"
        )

        prediction = models[policy].predict(

            [x[:n]]

        )[0]

        return A[

            int(
                np.argmax(prediction)
            )
        ]

    if policy == "ucb":

        return ucb.choose(

            (
                diagnosis,
                band,
                guess
            )
        )

    return base.choose(

        policy,

        (
            diagnosis,
            band,
            guess
        ),

        {}
    )


# ============================================================
# Sequential execution
# ============================================================

def play(

    dev,

    seed,

    fitted,

    policies=POLICIES
):

    estimator, models, ucb = fitted

    (
        root,
        order,
        _,
        signal,
        scale
    ) = initial(
        dev,
        seed
    )

    guess = estimator.predict(signal)

    cache = {
        (): root
    }

    paths = {}

    models_out = {}

    records = []

    for policy in policies:

        seq = ()

        for step in range(N):

            state = cache[seq]

            action = choose(

                policy,

                state,

                step,

                scale,

                guess,

                models,

                ucb
            )

            seq = seq + (action,)

            start = W + step * S

            if seq not in cache:

                cache[seq] = advance(

                    dev,

                    state,

                    order[start:start + S],

                    action
                )

            next_state = cache[seq]

            records.append([

                seed,

                policy,

                step + 1,

                *base.diagnose(
                    state.trace,
                    scale
                ),

                guess,

                state.previous,

                state.streak,

                state.lr,

                state.last,

                state.older,

                action,

                next_state.lr,

                state.trace[-1],

                next_state.trace[-1]
            ])

        paths[policy] = seq

        models_out[policy] = cache[seq].params

    return (

        models_out,

        paths,

        records
    )


def worker_init(history):

    global FITTED

    FITTED = restore(history)


def evaluate(job):

    dev, test, seed = job

    trained, paths, records = play(

        dev,

        seed,

        FITTED
    )

    # Test scoring happens only after
    # all policy decisions are complete.

    loss = np.stack([

        base.nll(
            trained[key],
            test
        )

        for key in POLICIES
    ])

    accuracy = [

        float(

            np.mean(

                base.forward(

                    trained[key],

                    test[0]

                )[1].argmax(1)

                == test[1]
            )
        )

        for key in POLICIES
    ]

    return (

        loss,

        accuracy,

        paths,

        records
    )


# ============================================================
# CSV
# ============================================================

def save_csv(
    path,
    header,
    rows
):

    with path.open(

        "x",

        newline="",

        encoding="utf8"

    ) as f:

        writer = csv.writer(f)

        writer.writerow(header)

        writer.writerows(rows)


# ============================================================
# Statistical report
# ============================================================

def report(
    tag,
    results,
    out
):

    losses = np.stack([

        row[0]

        for row in results
    ])

    scores = losses.mean(axis=2)

    accuracy = np.asarray([

        row[1]

        for row in results
    ])

    paths = [

        row[2]

        for row in results
    ]

    save_csv(

        out / (tag + "-steps.csv"),

        (
            "seed policy step diagnosis band "
            "guess previous streak lr last older "
            "action next_lr before after"
        ).split(),

        (
            row
            for result in results
            for row in result[3]
        )
    )

    np.savez_compressed(

        out / (tag + "-losses.npz"),

        losses=losses,

        seeds=list(EVAL),

        policies=POLICIES
    )

    indices = np.random.default_rng(
        42
    ).integers(

        len(EVAL),

        size=(
            10000,
            len(EVAL)
        )
    )

    summary = []

    paired = []

    for j, policy in enumerate(POLICIES):

        delta = (
            scores[:, j]
            - scores[:, 0]
        )

        low, high = np.quantile(

            delta[indices].mean(1),

            [0.025, 0.975]
        )

        different = [

            sum(

                a != b

                for a, b in zip(

                    path[policy],

                    path["memory"]
                )
            )

            for path in paths
        ]

        wins = int(
            sum(delta > 1e-10)
        )

        losses_count = int(
            sum(delta < -1e-10)
        )

        row = [

            tag,

            policy,

            scores[:, j].mean(),

            accuracy[:, j].mean(),

            delta.mean(),

            low,

            high,

            wins,

            len(EVAL) - wins - losses_count,

            losses_count,

            sum(different),

            len(
                set(
                    path[policy]
                    for path in paths
                )
            )
        ]

        summary.append(row)

        print(

            tag,

            policy,

            *(
                round(value, 6)
                for value in row[2:]
            ),

            flush=True
        )

        for i, seed in enumerate(EVAL):

            paired.append([

                tag,

                seed,

                policy,

                scores[i, j],

                accuracy[i, j],

                delta[i],

                different[i],

                *paths[i][policy]
            ])

    return summary, paired


# ============================================================
# Counterfactual sequence replay
# ============================================================

def replay(job):

    dev, test, seed, paths = job

    start, order, _, _, _ = initial(

        dev,

        seed
    )

    cache = {
        (): start
    }

    for path in sorted(set(paths)):

        for i in range(N):

            prefix = path[:i + 1]

            if prefix not in cache:

                j = W + i * S

                cache[prefix] = advance(

                    dev,

                    cache[prefix[:-1]],

                    order[j:j + S],

                    prefix[-1]
                )

    unique = {

        path: (

            cache[path].trace[-1],

            base.nll(

                cache[path].params,

                test

            ).mean()
        )

        for path in set(paths)
    }

    return (

        np.asarray([

            unique[path]

            for path in paths
        ]),

        len(cache) - 1
    )


def swap_gap(matrix):

    return float(

        matrix.mean()

        - np.diag(matrix).mean()
    )


# ============================================================
# Assignment audit
# ============================================================

def assignment_audit(
    tag,
    grid
):

    from scipy.optimize import linear_sum_assignment

    validation = grid[:, :, 0]

    test = grid[:, :, 1]

    n = len(test)

    i = np.arange(n)

    residual = (

        test

        - test.mean(0)[None, :]

        - test.mean(1)[:, None]

        + test.mean()
    )

    random_sd = np.sqrt(

        (residual ** 2).sum()

        /

        (
            n * n * (n - 1)
        )
    )

    # The validation assignment does not use test scores.

    j = linear_sum_assignment(
        validation
    )[1]

    assert np.array_equal(

        np.sort(j),

        i
    )

    # Retrospective bound only.

    bound = linear_sum_assignment(
        test
    )[1]

    own = float(
        test.trace() / n
    )

    shuffled = float(
        test.mean()
    )

    reassigned = float(
        test[i, j].mean()
    )

    lower = float(
        test[i, bound].mean()
    )

    row = [

        tag,

        own,

        shuffled,

        random_sd,

        reassigned,

        lower,

        shuffled - lower,

        shuffled - reassigned,

        shuffled - own,

        float(
            validation[i, j].mean()
        ),

        float(
            validation.mean()
        )
    ]

    print(
        "assignment",
        *row,
        flush=True
    )

    return row


# ============================================================
# Exchange experiment
# ============================================================

def exchange(

    out,

    sources,

    workers
):

    if (
        out / "KAIROS-swap.csv"
    ).exists():

        raise FileExistsError(
            "Use a new directory for another audit"
        )

    with (
        out / "KAIROS-paired.csv"
    ).open() as f:

        rows = list(
            csv.DictReader(f)
        )

    results = []

    detail = []

    assignments = []

    with ProcessPoolExecutor(
        workers
    ) as pool:

        for tag, source in sources:

            dev, test, _ = data(source)

            records = [

                row

                for row in rows

                if (

                    row["task"] == tag

                    and row["policy"] == "memory"
                )
            ]

            if [

                int(row["seed"])

                for row in records

            ] != list(EVAL):

                raise ValueError(
                    "Seed list mismatch"
                )

            paths = [

                tuple(

                    row[f"step{i + 1}"]

                    for i in range(N)
                )

                for row in records
            ]

            raw = list(

                pool.map(

                    replay,

                    [

                        (
                            dev,
                            test,
                            seed,
                            paths
                        )

                        for seed in EVAL
                    ]
                )
            )

            grid = np.stack([

                matrix

                for matrix, _ in raw
            ])

            np.testing.assert_allclose(

                np.diag(
                    grid[:, :, 1]
                ),

                [
                    float(row["loss"])
                    for row in records
                ],

                rtol=0,

                atol=1e-12
            )

            assignments.append(

                assignment_audit(
                    tag,
                    grid
                )
            )

            cost = sum(

                W + segments * S

                for _, segments in raw
            )

            indices = np.random.default_rng(
                42
            ).integers(

                len(records),

                size=(
                    10000,
                    len(records)
                )
            )

            for split, matrix in zip(

                (
                    "validation",
                    "test"
                ),

                (
                    grid[:, :, 0],
                    grid[:, :, 1]
                )
            ):

                bootstrap = [

                    swap_gap(

                        matrix[
                            np.ix_(ix, ix)
                        ]
                    )

                    for ix in indices
                ]

                low, high = np.quantile(

                    bootstrap,

                    [0.025, 0.975]
                )

                off = (

                    matrix.sum()
                    - matrix.trace()

                ) / (

                    len(records)
                    * (len(records) - 1)
                )

                row = [

                    tag,

                    split,

                    len(set(paths)),

                    float(
                        matrix.trace()
                        / len(records)
                    ),

                    float(
                        matrix.mean()
                    ),

                    off,

                    swap_gap(matrix),

                    low,

                    high,

                    cost
                ]

                results.append(row)

                print(
                    *row,
                    flush=True
                )

            detail.extend(

                [
                    tag,
                    seed,
                    other,
                    grid[i, j, 0],
                    grid[i, j, 1]
                ]

                for i, seed in enumerate(EVAL)

                for j, other in enumerate(EVAL)
            )

    save_csv(

        out / "KAIROS-assignment.csv",

        (
            "task own random_mean random_assignment_sd "
            "validation_chosen test_oracle "
            "oracle_headroom validation_chosen_gain "
            "own_gain validation_best validation_random"
        ).split(),

        assignments
    )

    save_csv(

        out / "KAIROS-swap.csv",

        (
            "task split unique_paths "
            "own shuffled_mean others_only "
            "shuffled_minus_own low95 high95 "
            "audit_updates"
        ).split(),

        results
    )

    save_csv(

        out / "KAIROS-replay.csv",

        (
            "task target_seed path_from_seed "
            "validation_loss test_loss"
        ).split(),

        detail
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
        default=4
    )

    parser.add_argument(
        "--swap",
        action="store_true"
    )

    parser.add_argument(
        "--audit-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.workers < 1:

        parser.error(
            "workers must be positive"
        )

    out = args.out

    if args.csv:

        sources = [
            ("custom", args.csv)
        ]

    else:

        sources = [

            ("digits", "digits"),

            ("wine", "wine"),

            ("iris", "iris")
        ]

    if args.audit_only:

        exchange(
            out,
            sources,
            args.workers
        )

        return

    out.mkdir(

        parents=True,

        exist_ok=False
    )

    start = time.perf_counter()

    if args.history:

        history = json.loads(

            args.history.read_text(
                encoding="utf8"
            )
        )

    else:

        dev = data("digits")[0]

        with ProcessPoolExecutor(

            args.workers

        ) as pool:

            history = learn(

                list(

                    pool.map(

                        collect,

                        [
                            (dev, seed)
                            for seed in CAL
                        ]
                    )
                )
            )

    (
        out / "KAIROS-forks.json"

    ).write_text(

        json.dumps(

            history,

            allow_nan=False
        )
    )

    fit_time = (
        time.perf_counter() - start
    )

    print(

        "calibration",

        len(history["rows"]),

        history["updates"],

        fit_time,

        flush=True
    )

    summary = []

    paired = []

    meta = dict(

        commit="e53a62e",

        calibration_seconds=fit_time,

        reused=bool(args.history),

        updates_per_policy_per_seed=END,

        workers=args.workers
    )

    with ProcessPoolExecutor(

        args.workers,

        initializer=worker_init,

        initargs=(history,)

    ) as pool:

        for tag, source in sources:

            dev, test, split = data(source)

            meta[tag] = list(
                map(len, split)
            )

            rows = list(

                pool.map(

                    evaluate,

                    [
                        (dev, test, seed)
                        for seed in EVAL
                    ]
                )
            )

            a, b = report(

                tag,

                rows,

                out
            )

            summary.extend(a)

            paired.extend(b)

    save_csv(

        out / "KAIROS-summary.csv",

        (
            "task policy loss accuracy "
            "minus_memory low95 high95 "
            "wins ties losses different_steps "
            "unique_paths"
        ).split(),

        summary
    )

    save_csv(

        out / "KAIROS-paired.csv",

        (
            "task seed policy loss accuracy "
            "minus_memory different_steps "
            "step1 step2 step3 step4 step5"
        ).split(),

        paired
    )

    meta["total_seconds"] = (

        time.perf_counter() - start
    )

    (
        out / "run.json"

    ).write_text(

        json.dumps(
            meta,
            indent=2
        )
    )

    print(meta)

    if args.swap:

        exchange(

            out,

            sources,

            args.workers
        )


if __name__ == "__main__":
    main()
