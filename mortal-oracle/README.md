# mortal-oracle

A minimal reconstruction of **"The Mortal Oracle"** and the artificial-sleep
experiment from the Physical Oracle Hypothesis (POH).

## The idea an oracle (a computing agent) is a *mortal* being. The more it is
used, the more it degrades — irreversibly. Rest and sleep restore it
partially, but never completely. In the reported artificial-sleep experiment,
the reported trajectory was:

- learning **stagnates at Loss 1.88**,
- sleep (noise injection) makes the loss **spike to 18.7** — the agitation
  of dreaming,
- after **reawakening**, the run reaches an **optimum of 0.038**.

## What this code does

`oracle.py` (numpy only) rebuilds that mechanism on a toy problem:

- **Landscape** — a 2-D function with several Gaussian valleys (one deep
  global valley, several shallower local ones) over a mild quadratic bowl.
- **Mortal oracle** — returns gradient estimates whose noise grows with a
  degradation parameter η. Every query increases η: wear is monotone and
  irreversible.
- **Sleep** — when the best loss stops improving (stagnation), the run
  stops querying, injects exploration noise into the position (the loss
  spikes), and η recovers toward a floor. After each sleep the floor
  itself rises, so every recovery is less complete than the last —
  the baseline worsens over a lifetime.
- **Reawakening** — fresher gradients plus a perturbed position let the
  run settle into a different valley and break the pre-sleep best.
- **Control** — the same run without sleep: the oracle only degrades and
  the run stays stuck in the first valley it found.

## Run

```
pip install numpy
python oracle.py
```

## Result of the included run (seed fixed at 4)

```
step  52  STAGNATION at best = 0.952 -> SLEEP #1: loss spiked to 2.766
          while dreaming; eta 1.56 -> 0.55 (floor now 0.30, never fully restored)
step  53  REAWAKENING: best 0.952 -> 0.082 (broke the pre-sleep best 0.952)
```

| | final best | sleeps | final η |
|---|---|---|---|
| with sleep | **0.082** (global valley) | 1 | 0.58 |
| without sleep (control) | 0.952 (stuck in local valley) | 0 | 18.00 |

The shape matches the reported trajectory: improvement → stagnation →
sleep with a worsening spike → reawakening past the previous best.
The number of sleeps needed varies with the seed (in tests with seeds
0–7 it ranged from 1 to about 14; nearly all runs reached the global
valley within the step budget).

## Honest limits

- **This is a reconstruction of the shape, not a reproduction of the
  numbers.** The original experiment's code was never published, and its
  exact problem setup is not fully specified in the articles. The values
  1.88 → 18.7 → 0.038 are the originally reported results, quoted above;
  this toy produces different absolute values (0.952 → 2.766 → 0.082).
- The landscape, the noise model, and the recovery rule (η falls to 35%
  of its gap above a floor that rises by 0.30 per sleep) are this
  implementation's choices, made to express the blog's stated mechanism:
  degradation is monotone, recovery is partial, and the recoverable
  baseline worsens. The blog does not prescribe these constants.
- Nothing here tests the hypothesis on a real learning system; it shows
  the mechanism runs and behaves the way the articles describe.
