# Follow-up probes: when does history beat a fixed rule?

Three probes on top of the KAIROS experiment (6 seeds each, train 240,
test 160 unless noted; positive "plateau − kairos" favors KAIROS).

## 1. More training data (original environment, 4 seeds)

| train | kairos | plateau | plateau − kairos |
|---|---|---|---|
| 60 | 4.3055 | 3.9980 | −0.3075 |
| 240 | 3.9949 | 3.9980 | +0.0031 |
| 960 | 3.9986 | 3.9980 | −0.0006 |

More data makes KAIROS converge *to* the fixed rule, not past it. On
this problem the rule is already near-optimal for every frequent
context: the learned table and the rule pick the same action almost
everywhere, and they differ only in the rarest contexts (as few as
1–7 training samples), where the history is least reliable.

## 2. Making the low band frequent (near-optimal starts 25% → 60%)

plateau 2.1342, kairos 2.2709 (plateau − kairos = −0.1367). KAIROS
lost *more*. The frequent low context is Plateau-low, where "hold" is
both the learned choice and the rule's choice — frequency alone does
not create an opening. A shrinkage history (local means pulled toward
pooled means) changed nothing on either environment.

## 3. A context variable the rule cannot see (`variant_amp.py`)

Each trial draws a noise amplitude ("calm" ×0.5 / "wild" ×2.0) that
scales the Langevin noise; the label is part of the context, so the
history can condition on it while the plateau rule cannot.

Result: kairos 4.7079, plateau 4.8313 (plateau − kairos = **+0.1234**).
KAIROS wins.

## Condition (as far as these probes show)

Remembered experience beats a fixed rule when **the context contains
a decision-relevant variable that the rule does not use, and each
context cell receives enough samples**. Data volume alone does not do
it; context frequency alone does not do it.

Honest limits: the amplitude label was given to the history directly.
In a real problem it must be *estimated* from the warmup trace — that
estimator is the next piece of work. The variable was also designed
to be decision-relevant; this demonstrates the condition, it does not
discover it in the wild. 6 seeds per probe.

## 4. Estimating the amplitude from the loss trace (`kairos_estimated.py`)

The label is no longer given. An estimator reads only the pre-intervention
loss trace — jitter J = median |L(t) − L(t−2)| over the last 30 warmup
losses, threshold = per-band median jitter of the training set — and the
history conditions on the *estimated* label. Two environments: warmup
temperature 0 (amplitude unobservable; control) and 0.001 (amplitude
leaks into the warmup noise). 12 seeds, train 240, test 160.

| | T = 0 | T = 0.001 |
|---|---|---|
| estimator accuracy | 0.5000 | 0.9318 |
| plateau | 4.91702 | 5.19105 |
| pooled | 4.78990 | 4.70278 |
| blind (history, no amp) | 4.60061 | 4.61730 |
| **estimated (KAIROS + estimate)** | **4.61683** | **4.50515** |
| oracle (true label) | 4.45360 | 4.40450 |
| simple (rule + same estimate) | 4.88043 | 4.60173 |

Checks that matter:

- At T = 0 the estimator is exactly at chance (0.5000) and estimated
  collapses onto blind (difference −0.016, CI crosses zero). No leakage.
- At T = 0.001, estimated beats blind by +0.112 (95% CI [+0.063, +0.166],
  10W/2T/0L) — the estimate adds real value on top of history alone.
- Estimated recovers about 87% of the oracle's edge over the fixed rule
  (0.686 of 0.787). The oracle gap that remains (−0.101, CI [−0.229,
  +0.004]) is the price of the ~7% estimation errors.
- Still open: estimated vs simple — a fixed rule given the *same*
  estimate. Estimated is ahead by +0.097 but the CI crosses zero
  ([−0.036, +0.198]) at 12 seeds. Whether history adds anything beyond
  the information itself is not yet resolved.

## 5. Sequential, 10-dimensional version (`kairos_seq.py`)

The one-decision trial is replaced by a trajectory in 10-D Ackley:
60 warmup steps, then 5 decision points 80 steps apart. Each choice
changes the state the next diagnosis sees. History learns from segment
gains. Policies are compared on paired trajectories (same start, same
noise). 4 seeds, train 80 trajectories, test 30. A UCB1 policy (bandit
baseline selecting from the same estimated table) is included.

Warmup temperature 0.001 (amplitude observable, estimator accuracy
0.9167), final loss after 460 steps (lower is better):

| policy | final loss | vs estimated |
|---|---|---|
| plateau (fixed rule) | 8.0431 | +2.5197 |
| simple (rule + same estimate) | 6.7160 | +1.1927 |
| blind (history, no amp) | 5.7647 | +0.2414 |
| pooled | 5.7009 | +0.1775 |
| **estimated** | **5.5234** | — |
| ucb (same table, UCB1) | 5.5235 | +0.0002 |
| oracle (true label) | 5.3793 | −0.1440 |

Findings:

- The comparison left open in section 4 resolves here: given the
  *same* estimated information, history beats the fixed rule by
  +1.19 (95% CI [+0.74, +1.64]). In a trajectory, the rule's single
  heuristic compounds at every decision point; the learned table
  conditions on diagnosis × band × amplitude jointly.
- UCB1 ties greedy selection on the same table (+0.0002). The gain
  is in the information and the table, not the selection rule.
- Control at temperature 0: estimator accuracy 0.4833 (chance), and
  estimated / blind / pooled / ucb all coincide near 5.63, while the
  oracle (5.2757) keeps its edge. No leakage, and when nothing is
  observable the history variants collapse onto each other.
- Even blind history beats the fixed rule by a wide margin in this
  setting (5.76 vs 8.04), unlike the one-decision 2-D case where the
  rule was near-optimal.

Limits: still a synthetic landscape, and final losses (~5.5) are far
from the Ackley optimum of 0 — this compares policies, it does not
solve the problem. Smaller config than sections 1–4 (4 seeds).

## 6. Real data: neural-network training control (`kairos_real.py`)

The history, estimator and UCB from the sections above, applied to
real supervised training (handwritten digits; the digits-calibrated
history then reused unchanged on wine classification). Five recovery
decisions in the late phase of training (warmup 1200 steps, segments
of 120), 64 test seeds. Test loss, lower is better. Reproduced
independently from the author's code; every reported number matched.

| policy | digits | wine |
|---|---|---|
| simple (fixed rule) | 0.09704 | 0.04402 |
| **estimated (KAIROS, short-term reward)** | **0.10155** | **0.04597** |
| ucb | 0.09585 | 0.04510 |
| keep (no intervention) | 0.09486 | 0.04383 |
| increase (always double LR) | 0.08911 | 0.04523 |
| reduce (always halve LR) | 0.09975 | 0.04368 |
| delayed (long-term reward) | 0.08911 | 0.04523 |

KAIROS lost on real data. It also lost to doing nothing. The cause
was localized by rescoring the *same* history with a long-term
reward R(t) = L(t) − L(T) instead of the segment gain
R(t) = L(t) − L(t+1): the choices reversed, digits improved from
0.10155 to 0.08911 — and the long-term version's actions became
identical to the always-double-LR fixed rule on both tasks. Under
short-term reward the history had learned the reward's artifact
(restore-best + lower LR looks good for one segment), not a
context-dependent judgment.

Also observed in the full output: blind, pooled and rollback finish
with exactly the estimated policy's losses on both tasks — in the
late phase the learned table's choices coincide with them.

Next verification targets, as posed by the author: what should
KAIROS remember? Current state plus the previous intervention, the
intervention streak count, the current learning rate, and delayed
effects. Context-dependent judgment on real data is still unproven.
