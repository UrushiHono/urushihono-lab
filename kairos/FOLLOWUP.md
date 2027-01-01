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
