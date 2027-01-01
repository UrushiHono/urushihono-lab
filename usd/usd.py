"""
USD — a stagnation-diagnosing meta-optimizer (minimal implementation).

An independent minimal implementation of the USD mechanism.

The proposal in one paragraph:
  Wrap any base optimizer. Watch multiple signals over a sliding window
  (loss dynamics, gradient statistics, parameter movement, oscillation).
  When stagnation is detected, diagnose it into one of six types and
  apply the type-specific intervention:

    Plateau                -> learning rate x2
    Oscillation            -> learning rate /2
    Deep Local Minimum     -> large noise injection
    Saddle Point           -> directional noise injection
    Noise Barrier          -> batch size x2        (not applicable here:
                                                    this demo is full-batch)
    Catastrophic Forgetting-> stronger regularization (not applicable here:
                                                    single task, no sequence)

  The papers claim theoretical guarantees (misdiagnosis rate decaying
  exponentially in window size; a convergence-speedup factor
  C_USD in [1.10, 1.44] under a PL condition) and report up to 49.6%
  improvement over SGD on a 2D Ackley benchmark. Those numbers come from
  the papers' own setups and are NOT reproduced here; this demo shows the
  mechanism running on the same benchmark family, nothing more.

Simplifications vs. the papers (stated, not hidden):
  - Oscillation is detected by the sign-change rate of loss differences,
    not by the papers' FFT analysis.
  - Saddle detection uses gradient-norm + window loss variance as a
    proxy, not a curvature estimate.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Benchmark: Ackley function (the USD papers' own benchmark), 2D.
# Global minimum f(0,0) = 0; many local minima.
# --------------------------------------------------------------------------

def ackley(x: np.ndarray) -> float:
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    d = len(x)
    s1 = np.sum(x ** 2)
    s2 = np.sum(np.cos(c * x))
    return float(-a * np.exp(-b * np.sqrt(s1 / d)) - np.exp(s2 / d) + a + np.e)


def ackley_grad(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(x)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        g[i] = (ackley(xp) - ackley(xm)) / (2 * eps)
    return g


# --------------------------------------------------------------------------
# USD wrapper
# --------------------------------------------------------------------------

class USD:
    def __init__(self, lr: float = 0.1, window: int = 50, check_every: int = 25,
                 cooldown: int = 100, seed: int = 0):
        self.lr = lr
        self.window = window
        self.check_every = check_every
        self.cooldown = cooldown
        self.rng = np.random.default_rng(seed)
        self.losses: list[float] = []
        self.grad_norms: list[float] = []
        self.positions: list[np.ndarray] = []
        self._cooldown_left = 0
        self.interventions: list[str] = []

    # -- diagnosis ------------------------------------------------------
    def _diagnose(self) -> str | None:
        if len(self.losses) < self.window:
            return None
        losses = np.array(self.losses[-self.window:])
        # Stagnation gate (the papers' premise: USD intervenes on detected
        # stagnation, not on healthy descent). If the best loss is still
        # improving across the window, do nothing.
        half = self.window // 2
        improvement = float(np.min(losses[:half]) - np.min(losses[half:]))
        if improvement > 1e-3 * (1.0 + abs(float(np.min(losses)))):
            return None
        grads = np.array(self.grad_norms[-self.window:])
        dloss = np.diff(losses)
        osc_rate = float(np.mean(np.diff(np.sign(dloss)) != 0)) if len(dloss) > 1 else 0.0
        slope = float(np.polyfit(np.arange(len(losses)), losses, 1)[0])
        move = float(np.linalg.norm(self.positions[-1] - self.positions[-self.window]))
        gnorm = float(np.mean(grads))

        if osc_rate > 0.45:
            return "Oscillation"
        if gnorm < 0.05 and move < 0.05 and abs(slope) < 1e-3:
            return "Deep Local Minimum"
        if gnorm < 0.05 and float(np.var(losses)) > 1e-4:
            return "Saddle Point"
        if abs(slope) < 1e-3:
            return "Plateau"
        return None

    # -- one optimization run -------------------------------------------
    def run(self, x0: np.ndarray, steps: int = 2000, use_usd: bool = True) -> dict:
        x = x0.astype(float).copy()
        lr = self.lr
        for step in range(steps):
            loss = ackley(x)
            g = ackley_grad(x)
            self.losses.append(loss)
            self.grad_norms.append(float(np.linalg.norm(g)))
            self.positions.append(x.copy())
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
            if (use_usd and step > 0 and step % self.check_every == 0
                    and self._cooldown_left == 0):
                diag = self._diagnose()
                if diag == "Oscillation":
                    lr /= 2.0
                    self.interventions.append(f"step {step}: Oscillation -> lr={lr:.4f}")
                    self._cooldown_left = self.cooldown
                elif diag == "Plateau":
                    lr *= 2.0
                    self.interventions.append(f"step {step}: Plateau -> lr={lr:.4f}")
                    self._cooldown_left = self.cooldown
                elif diag == "Deep Local Minimum":
                    x = x + self.rng.normal(0.0, 0.5, size=x.shape)
                    self.interventions.append(f"step {step}: Deep Local Minimum -> noise injection")
                    self._cooldown_left = self.cooldown
                elif diag == "Saddle Point":
                    direction = g / (np.linalg.norm(g) + 1e-12)
                    x = x + direction * 0.3 + self.rng.normal(0.0, 0.1, size=x.shape)
                    self.interventions.append(f"step {step}: Saddle Point -> directional noise")
                    self._cooldown_left = self.cooldown
            x = x - lr * g
        return {"final_loss": ackley(x), "final_x": x,
                "interventions": list(self.interventions)}


def demo() -> None:
    starts = [np.array([3.5, 3.0]), np.array([-3.0, 2.5]), np.array([2.8, -3.4]),
              np.array([-2.2, -2.9]), np.array([4.0, 1.5])]
    plain, wrapped = [], []
    for i, x0 in enumerate(starts):
        p = USD(seed=i).run(x0, use_usd=False)
        u = USD(seed=i).run(x0, use_usd=True)
        plain.append(p["final_loss"])
        wrapped.append(u["final_loss"])
        print(f"start {x0}: plain={p['final_loss']:.3f}  USD={u['final_loss']:.3f}  "
              f"interventions={len(u['interventions'])}")
        for line in u["interventions"][:4]:
            print("    ", line)
    print(f"\nmean final loss: plain={np.mean(plain):.3f}  USD={np.mean(wrapped):.3f}")


if __name__ == "__main__":
    demo()
