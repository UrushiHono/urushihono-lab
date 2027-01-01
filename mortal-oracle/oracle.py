"""
mortal-oracle: a minimal reconstruction of "The Mortal Oracle" /
artificial-sleep experiment.

The idea:
  An oracle (a computing agent that answers gradient queries) is a
  *mortal* being: it degrades irreversibly the more it is used.
  Rest / sleep partially restores it, but never completely -- the
  baseline it can recover to worsens a little with every sleep.
  In the reported artificial-sleep experiment, learning stagnated at
  Loss 1.88, sleep (noise injection) made it spike to 18.7, and after
  reawakening the run reached an optimum of 0.038.

This file reconstructs the *shape* of that reported trajectory with a
toy problem. It is NOT a reproduction of the original numbers: the
original experiment code was never published. See README.md.

Mechanism implemented here:
  - Landscape: a 2-D function with several Gaussian valleys (one deep
    global valley, several shallower local ones) over a mild bowl.
  - Oracle: returns gradient estimates whose noise grows with a
    degradation parameter eta. Every query increases eta (monotone,
    irreversible).
  - Optimizer: plain gradient descent through the oracle. When the
    best loss stops improving (stagnation), it enters a SLEEP phase:
      * queries stop,
      * exploration noise is injected into the position
        (the loss spikes -- the "dream agitation"),
      * eta recovers toward a floor -- but the floor itself rises
        after every sleep, so recovery is never complete
        (irreversibility).
  - After waking, fresher gradients + a perturbed position let the
    run settle into a different (hopefully deeper) valley and break
    the pre-sleep best.
  - A no-sleep control run uses the same budget: the oracle just
    degrades and the run stays stuck in the first valley.

Dependencies: numpy only.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------
# Landscape: Gaussian valleys over a mild quadratic bowl.
#   f(x) = OFFSET + BOWL * |x|^2 - sum_i depth_i * exp(-|x-c_i|^2 / (2 s_i^2))
# Valley 0 is a shallow local minimum (where the run starts and stalls).
# Valley 1 is the deep global minimum.
# ----------------------------------------------------------------------

VALLEYS = [
    # center,            depth, sigma
    (np.array([-1.5, -1.0]), 1.6, 0.55),   # local  (start basin)
    (np.array([ 1.8,  1.2]), 2.6, 0.70),   # global
    (np.array([ 2.2, -1.6]), 1.2, 0.50),   # local
    (np.array([-2.0,  1.8]), 1.0, 0.50),   # local
]
OFFSET = 2.3
BOWL = 0.08


def true_f(x: np.ndarray) -> float:
    v = OFFSET + BOWL * float(x @ x)
    for c, depth, s in VALLEYS:
        d = x - c
        v -= depth * float(np.exp(-(d @ d) / (2.0 * s * s)))
    return v


def true_grad(x: np.ndarray) -> np.ndarray:
    g = 2.0 * BOWL * x
    for c, depth, s in VALLEYS:
        d = x - c
        w = depth * float(np.exp(-(d @ d) / (2.0 * s * s))) / (s * s)
        g = g + w * d
    return g


# ----------------------------------------------------------------------
# The mortal oracle.
# ----------------------------------------------------------------------

class MortalOracle:
    """Gradient oracle that degrades irreversibly with use.

    eta            : current degradation level (drives gradient noise).
    eta_floor      : the level eta can recover down to during sleep.
                     It rises after every sleep -> recovery is partial
                     and the baseline worsens over a lifetime.
    """

    def __init__(self, rng: np.random.Generator,
                 sigma0: float = 0.05, eta_growth: float = 0.03,
                 recovery: float = 0.35, floor_step: float = 0.30):
        self.rng = rng
        self.sigma0 = sigma0
        self.eta_growth = eta_growth
        self.recovery = recovery          # fraction of the gap to the floor that sleep closes... inverted below
        self.floor_step = floor_step
        self.eta = 0.0
        self.eta_floor = 0.0
        self.queries = 0
        self.sleeps = 0

    @property
    def noise_std(self) -> float:
        return self.sigma0 * (1.0 + self.eta)

    def grad(self, x: np.ndarray) -> np.ndarray:
        g = true_grad(x) + self.rng.normal(0.0, self.noise_std, size=x.shape)
        self.queries += 1
        self.eta += self.eta_growth       # every query wears the oracle down
        return g

    def sleep(self) -> tuple[float, float]:
        """Rest: eta falls toward the floor (partial recovery), then the
        floor itself rises -- the next recovery will be less complete."""
        before = self.eta
        self.eta = self.eta_floor + (self.eta - self.eta_floor) * self.recovery
        self.eta_floor += self.floor_step  # irreversibility: baseline worsens
        self.sleeps += 1
        return before, self.eta


# ----------------------------------------------------------------------
# Optimization run, with or without sleep.
# ----------------------------------------------------------------------

SUCCESS_LOSS = 0.25   # clearly inside the global valley (its minimum is ~0.07)


def run(use_sleep: bool, seed: int = 0, max_steps: int = 600,
        lr: float = 0.15, patience: int = 40,
        sleep_len: int = 30, dream_step: float = 0.55,
        verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    oracle = MortalOracle(rng)
    x = np.array([-1.4, -0.9])            # starts in the shallow local valley
    best = true_f(x)
    stall = 0
    events: list[str] = []
    milestones: list[tuple[int, float]] = [(0, best)]
    pre_sleep_best = best
    spike_max: float | None = None

    def log(msg: str) -> None:
        events.append(msg)
        if verbose:
            print(msg)

    for step in range(1, max_steps + 1):
        g = oracle.grad(x)
        x = x - lr * g
        f = true_f(x)

        if f < best - 1e-4:
            if best >= SUCCESS_LOSS and f < SUCCESS_LOSS and use_sleep:
                log(f"  step {step:3d}  REAWAKENING: best {best:.3f} -> {f:.3f} "
                    f"(broke the pre-sleep best {pre_sleep_best:.3f})")
            best = f
            stall = 0
            milestones.append((step, best))
        else:
            stall += 1

        if best < SUCCESS_LOSS:
            log(f"  step {step:3d}  reached the global valley: best = {best:.3f}")
            break

        if use_sleep and stall >= patience:
            pre_sleep_best = best
            worst = f
            for _ in range(sleep_len):   # dreaming: no queries, noise only
                x = x + rng.normal(0.0, dream_step, size=x.shape)
                worst = max(worst, true_f(x))
            spike_max = worst if spike_max is None else max(spike_max, worst)
            eta_before, eta_after = oracle.sleep()
            log(f"  step {step:3d}  STAGNATION at best = {best:.3f} -> "
                f"SLEEP #{oracle.sleeps}: loss spiked to {worst:.3f} while dreaming; "
                f"eta {eta_before:.2f} -> {eta_after:.2f} "
                f"(floor now {oracle.eta_floor:.2f}, never fully restored)")
            stall = 0

    summary = {
        "use_sleep": use_sleep,
        "final_best": best,
        "queries": oracle.queries,
        "sleeps": oracle.sleeps,
        "final_eta": oracle.eta,
        "eta_floor": oracle.eta_floor,
        "spike_max": spike_max,
        "steps_run": step,
        "events": events,
        "milestones": milestones,
    }
    return summary


def main() -> None:
    print("=== Mortal Oracle: run WITH sleep ===")
    s = run(use_sleep=True, seed=4)
    print(f"  -> final best {s['final_best']:.3f} after {s['steps_run']} steps, "
          f"{s['queries']} queries, {s['sleeps']} sleeps, "
          f"worst sleep spike {s['spike_max']:.3f}, final eta {s['final_eta']:.2f}")

    print("\n=== Control: run WITHOUT sleep (same budget) ===")
    n = run(use_sleep=False, seed=4, verbose=False)
    print(f"  -> final best {n['final_best']:.3f} after {n['steps_run']} steps, "
          f"{n['queries']} queries, 0 sleeps, final eta {n['final_eta']:.2f} "
          f"(oracle degraded, run stuck in the first valley)")

    print("\n=== Comparison ===")
    print(f"  with sleep   : best {s['final_best']:.3f}  (sleeps {s['sleeps']}, "
          f"spike up to {s['spike_max']:.3f})")
    print(f"  without sleep: best {n['final_best']:.3f}  (stuck; eta grew to "
          f"{n['final_eta']:.2f} with no recovery)")


if __name__ == "__main__":
    main()
