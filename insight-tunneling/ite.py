"""
Insight Tunneling Equation (ITE) — minimal working simulator.

The framework: insight formulated as barrier tunneling. A stagnation
detector triggers a temperature raise (Surrender Module / noise
injection); the cooling afterwards is the Inverse Modulation. A third
proposed module, the Semantic Noise Injector, is represented here only
by the temperature noise itself.

This code is an independent minimal implementation of the mechanism on
a toy landscape. It demonstrates that the mechanism runs. It does not
validate the framework's claims about real AI systems.

Mechanism, as implemented:
  Langevin dynamics on a double-well potential. Plain dynamics at low
  temperature stays trapped in the shallow well (stagnation).
  A stagnation detector watches a sliding window; when progress stalls,
  the Surrender Module raises the effective temperature (accept worse,
  inject noise) for a burst; Inverse Modulation then cools the system
  back down. During the hot burst the trajectory can cross the barrier —
  the "tunnel event".

Known weakness, visible in the demo: the detector cannot distinguish a
bad local minimum from the global one (it has no goal vector — the same
open problem the source papers flag). Bursts therefore also fire at the
optimum and can eject the trajectory again. The demo's claim is the
crossing itself: plain dynamics never crosses; ITE does.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Toy landscape: asymmetric double well.
# V(x) = (x^2 - 1)^2 - 0.3 x   -> shallow well near x=-1, deep well near x=+1
# --------------------------------------------------------------------------

def V(x: float) -> float:
    return (x * x - 1.0) ** 2 - 0.3 * x


def dV(x: float) -> float:
    return 4.0 * x * (x * x - 1.0) - 0.3


# --------------------------------------------------------------------------
# Modules (the framework's three proposed modules)
# --------------------------------------------------------------------------

class StagnationDetector:
    """Stagnation = windowed best-value improvement below epsilon."""

    def __init__(self, window: int = 200, eps: float = 1e-3):
        self.window = window
        self.eps = eps
        self.history: list[float] = []

    def update(self, value: float) -> bool:
        self.history.append(value)
        if len(self.history) < self.window:
            return False
        recent_best = min(self.history[-self.window:])
        older_best = min(self.history[:-self.window]) if len(self.history) > self.window else np.inf
        return (older_best - recent_best) < self.eps


class SurrenderModule:
    """On stagnation: raise effective temperature for a burst, then cool
    (Inverse Modulation = the cooling schedule back to base temperature)."""

    def __init__(self, t_base: float = 0.02, t_hot: float = 1.2, burst: int = 1500,
                 cool: int = 300):
        self.t_base = t_base
        self.t_hot = t_hot
        self.burst = burst
        self.cool = cool
        self._remaining = 0

    def trigger(self) -> None:
        self._remaining = self.burst

    def temperature(self) -> float:
        if self._remaining > 0:
            self._remaining -= 1
            if self._remaining >= self.cool:
                return self.t_hot  # hold hot: the phase-transition window
            # inverse modulation: linear cool-down at the end of the burst
            frac = self._remaining / self.cool
            return self.t_base + (self.t_hot - self.t_base) * frac
        return self.t_base

    @property
    def active(self) -> bool:
        return self._remaining > 0


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run(steps: int = 9000, ite: bool = True, seed: int = 7, lr: float = 0.01) -> dict:
    rng = np.random.default_rng(seed)
    x = -1.0  # start in the shallow well
    detector = StagnationDetector()
    surrender = SurrenderModule()
    log = []
    crossed_at = None
    stagnations = 0
    for step in range(steps):
        temp = surrender.temperature() if ite else surrender.t_base
        x = x - lr * dV(x) + np.sqrt(2.0 * temp * lr) * rng.standard_normal()
        if ite and not surrender.active and detector.update(V(x)):
            surrender.trigger()
            stagnations += 1
            log.append(f"step {step}: stagnation detected -> surrender (Teff up)")
            detector.history.clear()
        if crossed_at is None and x > 0.5:
            crossed_at = step
            log.append(f"step {step}: barrier crossed (tunnel event), x={x:.2f}")
    return {
        "mode": "ITE" if ite else "plain",
        "final_x": round(float(x), 3),
        "final_V": round(float(V(x)), 4),
        "crossed_at": crossed_at,
        "stagnation_events": stagnations,
        "log": log,
    }


if __name__ == "__main__":
    for ite in (False, True):
        r = run(ite=ite)
        print(r["mode"], "->", {k: r[k] for k in ("final_x", "final_V", "crossed_at", "stagnation_events")})
        for line in r["log"]:
            print("   ", line)
