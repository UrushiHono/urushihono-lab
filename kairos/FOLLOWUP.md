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
