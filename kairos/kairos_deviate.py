"""Deviation learning for KAIROS (FOLLOWUP section 9).

Default: a fixed schedule. Learn only the value of breaking it
at this moment:

    advantage(a) = log( L_end(scheduled) / L_end(a) )

where L_end(a) is the terminal validation loss after taking a
once and following the schedule afterwards. Both branches share
the subsequent steps and minibatches. At deployment the policy
deviates only when the predicted advantage of the best
alternative exceeds k times the forest's own disagreement
(tree standard deviation); otherwise it follows the schedule.

Calibration trajectories follow the schedule itself, so the
recorded states are on-schedule states. Base schedule is the
fixed five moves found in section 8, used unchanged for all
tasks; on iris that schedule is known to be bad, which makes
iris the stress test for anchoring.

Requires kairos_fork.py (commit 8a3598b) and the fork history
for the memory reference policy.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import kairos_fork as kf
import kairos_real as base
from kairos_estimated import AmplitudeEstimator

SCHED = ("warm", "warm", "warm", "hot", "hot")
CAL = range(7100, 7196)
EVAL = range(8100, 8164)
ALT = {s: [a for a in kf.A if a != s] for s in set(SCHED)}
FORKS = Path(__file__).with_name("forks-history.json")


def branch_end(dev, state, order, step, action):
    """Take `action` for one segment, then follow the schedule."""
    start = kf.W + step * kf.S
    node = kf.advance(dev, state, order[start:start + kf.S], action)
    for j in range(step + 1, kf.N):
        s0 = kf.W + j * kf.S
        node = kf.advance(dev, node, order[s0:s0 + kf.S], SCHED[j])
    return node


def collect_dev(job):
    dev, seed = job
    state, order, _, signal, scale = kf.initial(dev, seed)
    rows = []
    for step in range(kf.N):
        ends = {}
        nodes = {}
        for a in kf.A:
            node = branch_end(dev, state, order, step, a)
            nodes[a] = node
            ends[a] = node.trace[-1]
        rows.append(dict(
            x=kf.features(state, step, scale, False),
            sched=SCHED[step],
            end=[ends[a] for a in kf.A],
        ))
        state = kf.advance(
            dev, state,
            order[kf.W + step * kf.S: kf.W + (step + 1) * kf.S],
            SCHED[step],
        )
    return signal, rows


def fit_models(jobs):
    estimator = AmplitudeEstimator().fit([j[0] for j in jobs])
    rows = []
    for signal, path in jobs:
        wild = estimator.predict(signal) == "wild"
        for row in path:
            row["x"][5] = int(wild)
            rows.append(row)
    x = np.asarray([r["x"] for r in rows], dtype=float)
    models = {}
    for sched_action, alts in ALT.items():
        sub = [r for r in rows if r["sched"] == sched_action]
        xs = np.asarray([r["x"] for r in sub], dtype=float)
        base_end = np.asarray([r["end"][kf.A.index(sched_action)] for r in sub])
        y = np.log(np.maximum(base_end, 1e-12)[:, None]
                   / np.maximum(np.asarray([r["end"] for r in sub])[:, [kf.A.index(a) for a in alts]], 1e-12))
        models[sched_action] = (
            alts,
            ExtraTreesRegressor(n_estimators=48, min_samples_leaf=8,
                                random_state=42, n_jobs=1).fit(xs, y),
        )
    return estimator, models, len(rows)


def predict_adv(model_pack, x):
    alts, model = model_pack
    means, stds = [], []
    for j in range(len(alts)):
        preds = np.array([t.predict([x])[0][j] for t in model.estimators_])
        means.append(float(preds.mean()))
        stds.append(float(preds.std()))
    return alts, np.array(means), np.array(stds)


def play_dev(dev, seed, fitted, fork_fitted):
    estimator, models = fitted
    f_est, f_models, f_ucb = fork_fitted
    root, order, _, signal, scale = kf.initial(dev, seed)
    guess = estimator.predict(signal)
    cache = {(): root}
    out = {}
    for policy in ("sched", "dev0", "dev1", "memory", "simple"):
        seq = ()
        for step in range(kf.N):
            state = cache[seq]
            if policy == "sched":
                action = SCHED[step]
            elif policy in ("dev0", "dev1"):
                k = 0.0 if policy == "dev0" else 1.0
                x = kf.features(state, step, scale, guess == "wild")
                alts, means, stds = predict_adv(models[SCHED[step]], x)
                j = int(np.argmax(means))
                action = alts[j] if means[j] > k * stds[j] else SCHED[step]
            elif policy == "memory":
                action = kf.choose("memory", state, step, scale, guess, f_models, f_ucb)
            else:
                diagnosis, band = base.diagnose(state.trace, scale)
                action = "hold" if diagnosis == "progress" else base.choose(
                    "simple", (diagnosis, band, guess), {})
            seq = seq + (action,)
            if seq not in cache:
                s0 = kf.W + step * kf.S
                cache[seq] = kf.advance(dev, cache[seq[:-1]], order[s0:s0 + kf.S], action)
        out[policy] = cache[seq].params
    return out


def main():
    dev_digits = kf.data("digits")[0]
    with ProcessPoolExecutor(6) as pool:
        jobs = list(pool.map(collect_dev, [(dev_digits, s) for s in CAL]))
    estimator, models, nrows = fit_models(jobs)
    print(f"calibration rows: {nrows}")
    history = json.loads(FORKS.read_text())
    fork_fitted = kf.restore(history)
    fitted = (estimator, models)
    for tag in ("digits", "wine", "iris"):
        dev, test, _ = kf.data(tag)
        losses = {p: [] for p in ("sched", "dev0", "dev1", "memory", "simple")}
        for seed in EVAL:
            out = play_dev(dev, seed, fitted, fork_fitted)
            for p, params in out.items():
                losses[p].append(float(base.nll(params, test).mean()))
        ref = np.array(losses["sched"])
        line = [f"{tag}"]
        for p, vals in losses.items():
            v = np.array(vals)
            line.append(f"{p}={v.mean():.6f}")
            if p not in ("sched",):
                d = v - ref
                line.append(f"(vs sched {d.mean():+.6f})")
        print(" ".join(line), flush=True)


if __name__ == "__main__":
    main()
