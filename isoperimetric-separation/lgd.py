"""
Local Generative Dimension (LGD) -- operational reproduction attempt.

An independent implementation attempt of the isoperimetric-separation
framework.

What the framework proposes:
  - A local generative dimension D_gen^loc for solution spaces.
  - An isoperimetric separation hypothesis: near the phase transition,
    SAT has D_gen^loc = Theta(n), while GI (graph isomorphism) has
    O(log n).
  - Experiments: iterative threshold exploration (ITE) with Metropolis
    MCMC, n = 12..15, 50 instances each, reporting roughly linear
    scaling near the satisfiability threshold (about 9.8 at n=12,
    about 13.2 at n=15), and "Despair" (loss of ergodicity) on the
    UNSAT side in over 92% of instances.
  - The framework's own later version declares circularity and
    small-scale limits.

What this code does:
  The original does not publish the full estimation procedure, so this
  is an OPERATIONAL PROXY, not a faithful re-implementation:
  - Random 3-SAT instances (n variables, m = round(alpha * n) clauses).
  - Metropolis sampler: state = assignment, energy = number of
    unsatisfied clauses, fixed temperature, single-variable flips.
  - Collect low-energy samples; estimate a dimension proxy by the
    participation ratio of the sample covariance eigenvalues,
    PR = (sum l)^2 / sum(l^2).
  - Ergodicity indicators: acceptance rate and number of distinct
    states visited. "Despair" is flagged when the sampler effectively
    stops moving (very few distinct states relative to steps).

  The numbers produced here are NOT expected to match the original
  report; they test whether the qualitative pattern (dimension growing
  with n on the SAT side, ergodicity loss on the UNSAT side) appears
  under this proxy. See README.md for measured results and limits.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Random 3-SAT
# --------------------------------------------------------------------------

class ThreeSAT:
    def __init__(self, n: int, alpha: float, rng: np.random.Generator):
        self.n = n
        self.m = int(round(alpha * n))
        # clauses: vars (m,3) indices, signs (m,3) True = positive literal
        self.vars = np.stack([rng.choice(n, size=3, replace=False)
                              for _ in range(self.m)])
        self.signs = rng.random((self.m, 3)) < 0.5
        # occurrence list per variable
        self.occ: list[list[int]] = [[] for _ in range(n)]
        for c in range(self.m):
            for v in self.vars[c]:
                self.occ[int(v)].append(c)

    def clause_true_counts(self, x: np.ndarray) -> np.ndarray:
        lit = np.where(self.signs, x[self.vars], ~x[self.vars])
        return lit.sum(axis=1)

    def energy(self, x: np.ndarray) -> int:
        return int(np.sum(self.clause_true_counts(x) == 0))


# --------------------------------------------------------------------------
# Metropolis sampler with incremental energy updates
# --------------------------------------------------------------------------

class MetropolisSampler:
    def __init__(self, sat: ThreeSAT, temperature: float = 1.0,
                 rng: np.random.Generator | None = None):
        self.sat = sat
        self.T = temperature
        self.rng = rng or np.random.default_rng()
        self.x = self.rng.random(sat.n) < 0.5
        self.counts = sat.clause_true_counts(self.x)
        self.energy = int(np.sum(self.counts == 0))
        self.accepted = 0
        self.proposed = 0

    def _clause_ok(self, c: int, x: np.ndarray) -> int:
        cnt = 0
        for j in range(3):
            v = int(self.sat.vars[c, j])
            lit = x[v] if self.sat.signs[c, j] else not x[v]
            if lit:
                cnt += 1
        return cnt

    def step(self) -> None:
        sat = self.sat
        v = int(self.rng.integers(sat.n))
        clauses = sat.occ[v]
        old_counts = {c: self.counts[c] for c in clauses}
        # energy delta if we flip v
        self.x[v] = ~self.x[v]
        delta = 0
        new_counts = {}
        for c in clauses:
            nc = self._clause_ok(c, self.x)
            new_counts[c] = nc
            delta += (1 if nc == 0 else 0) - (1 if old_counts[c] == 0 else 0)
        self.proposed += 1
        if delta <= 0 or self.rng.random() < np.exp(-delta / self.T):
            self.energy += delta
            for c, nc in new_counts.items():
                self.counts[c] = nc
            self.accepted += 1
        else:
            self.x[v] = ~self.x[v]  # revert

    def run(self, steps: int, burn_in: int, sample_every: int):
        samples = []
        seen = set()
        for s in range(steps):
            self.step()
            seen.add(self.x.tobytes())
            if s >= burn_in and (s - burn_in) % sample_every == 0:
                samples.append(np.where(self.x, 1.0, -1.0))
        return np.array(samples), {
            "acceptance_rate": self.accepted / max(self.proposed, 1),
            "distinct_states": len(seen),
            "steps": steps,
            "final_energy": self.energy,
        }


# --------------------------------------------------------------------------
# Dimension proxy: participation ratio of covariance eigenvalues
# --------------------------------------------------------------------------

def participation_ratio(samples: np.ndarray) -> float:
    if len(samples) < 3:
        return 0.0
    cov = np.cov(samples.T)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0.0, None)
    denom = float(np.sum(eig ** 2))
    if denom == 0.0:
        return 0.0
    return float((np.sum(eig) ** 2) / denom)


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------

def run_instance(n: int, alpha: float, seed: int,
                 steps: int = 15000, burn_in: int = 5000,
                 sample_every: int = 10, temperature: float = 1.0) -> dict:
    rng = np.random.default_rng(seed)
    sat = ThreeSAT(n, alpha, rng)
    sampler = MetropolisSampler(sat, temperature=temperature, rng=rng)
    samples, stats = sampler.run(steps, burn_in, sample_every)
    pr = participation_ratio(samples)
    # Despair (operational): the sampler visited very few distinct states
    # relative to the number of steps -> ergodicity effectively lost.
    despair = stats["distinct_states"] < 0.02 * steps
    return {"n": n, "alpha": alpha, "m": sat.m, "pr": pr, **stats,
            "despair": despair}


def _table(configs, n_instances: int = 10, temperature: float = 1.0) -> None:
    print(f"{'n':>3} {'alpha':>5} {'m':>4} {'PR(mean)':>9} {'PR(sd)':>7} "
          f"{'accept':>7} {'distinct':>9} {'despair':>8}")
    for n, alpha in configs:
        rows = [run_instance(n, alpha, seed=1000 + 97 * i,
                             temperature=temperature)
                for i in range(n_instances)]
        prs = np.array([r["pr"] for r in rows])
        acc = np.mean([r["acceptance_rate"] for r in rows])
        dist = np.mean([r["distinct_states"] for r in rows])
        desp = np.mean([r["despair"] for r in rows])
        print(f"{n:>3} {alpha:>5} {rows[0]['m']:>4} {prs.mean():>9.2f} "
              f"{prs.std():>7.2f} {acc:>7.3f} {dist:>9.0f} {desp:>7.0%}")


def main() -> None:
    import sys
    configs = [(12, 3.5), (12, 5.0), (15, 3.5), (15, 5.0)]
    if "--scan" in sys.argv:
        # Supplementary: temperature sensitivity of the ergodicity
        # indicators (see README). Despair appears on the UNSAT side
        # first as temperature drops, then everywhere.
        for T in (0.5, 0.3):
            print(f"--- T = {T} ---")
            _table(configs, temperature=T)
    else:
        _table(configs)


if __name__ == "__main__":
    main()
