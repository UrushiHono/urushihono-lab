# urushihono-lab

Working implementations of a set of proposed mechanisms for detecting
and escaping "stuck" states — in dialogue, in optimization, and in
search — each built as a small, runnable, honestly-labelled experiment.

Every mechanism was inventoried first (see `MECHANISMS.md`); the ones
specified concretely enough to build were implemented. The code here is
an independent implementation written to check whether the mechanisms
actually run — not to claim the underlying theories are proven.

## Modules

| Directory | Mechanism |
|---|---|
| `isoperimetric-dialogue/` | Isoperimetric cybernetics: the Fiedler value of a semantic proximity graph detects a stuck dialogue; RED/YELLOW/GREEN control law |
| `insight-tunneling/` | Insight Tunneling Equation (ITE): stagnation detection → surrender (raise effective temperature) → barrier crossing → inverse-modulation cooling |
| `usd/` | USD: a stagnation-diagnosing meta-optimizer (6 diagnosis types, type-specific interventions) |
| `computational-residue/` | Computational residue: determinant (polynomial time) vs permanent (#P-complete) — the tractability wall measured directly |
| `isoperimetric-separation/` | Isoperimetric separation / local generative dimension: Metropolis MCMC on small random 3-SAT near the threshold; Hope/Despair asymmetry |
| `mortal-oracle/` | The Mortal Oracle / artificial sleep: an irreversibly degrading oracle, partial recovery through sleep (noise), reawakening |
| [kairos/](kairos/README.md) | Learn which intervention to use from earlier USD diagnoses and outcomes, then compare with fixed rules on held-out Ackley trials |

Mechanisms that are not code yet — and the reason for each — are
summarized in `docs/concepts.md`.

## Run

Run everything at once (each demo in sequence, with a verdict per
module):

```
python run_all.py
```

KAIROS reuses the USD and ITE files in this checkout. Run its demo with
`python kairos/kairos.py` and its tests with `python -m unittest discover -s kairos`.
The only external dependency is NumPy.

To run an individual script from its directory:

```
cd <module>
python <module>.py
```

## Honest status

- KAIROS is an operational example. On 20 fresh seeds the simple
  plateau rule had a lower average loss than the learned policy.
  See [the protocol and limitations](kairos/README.md).

- These are mechanism demonstrations on toy problems. None of them
  validates the underlying theories' claims about real AI systems, and
  the module READMEs say so individually, including where the original
  proposals state their own limits.
- Numbers quoted as "reported" in module READMEs are the values
  reported in the original proposals — not reproduced results, except
  where a README explicitly says a reproduction was attempted and what
  came out. One reported result (a 92% "Despair" rate) did **not**
  reproduce; see `isoperimetric-separation/README.md`.
- One mechanism (SQR) exists under two different definitions in the
  original drafts. That inconsistency is recorded as found in
  `docs/concepts.md`, not silently fixed.

Implementation: UrushiHono.
