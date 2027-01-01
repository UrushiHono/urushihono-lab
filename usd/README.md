# usd

A minimal implementation of USD, a stagnation-diagnosing
meta-optimizer. This code is an independent minimal implementation
of the mechanism.

## Mechanism

Wrap gradient descent. Over a sliding window, watch loss dynamics,
gradient statistics, parameter movement, and oscillation. First gate on
**stagnation** (the papers' premise: intervene only when progress has
actually stalled), then diagnose the type and intervene:

| Diagnosis | Intervention |
|---|---|
| Plateau | learning rate ×2 |
| Oscillation | learning rate ÷2 |
| Deep Local Minimum | large noise injection |
| Saddle Point | directional noise injection |
| Noise Barrier | batch size ×2 (n/a in this full-batch demo) |
| Catastrophic Forgetting | stronger regularization (n/a: single task) |

Demo (2-D Ackley, the papers' own benchmark family, 5 fixed starts,
2,000 steps): plain gradient descent ends at mean loss 2.908; the
USD-wrapped run ends at 0.513, better on all five starts.

## Honest limits

- The papers report up to 49.6% improvement over SGD and a theoretical
  speedup factor C_USD ∈ [1.10, 1.44]. Those numbers come from the
  papers' own setups and are **not** reproduced or confirmed here.
- Oscillation is detected by sign-change rate of loss differences, not
  the papers' FFT analysis; saddle detection is a proxy without a
  curvature estimate.
- Diagnosis thresholds are placeholders, as in the original drafts.

## Run

```
pip install numpy
python usd.py
```
