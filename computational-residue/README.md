# computational-residue

Measuring the determinant / permanent tractability wall — the contrast
behind the notion of "computational residue".

An independent minimal implementation that measures the phenomenon
described below. See "Honest limits".

## The idea

The determinant and the permanent differ by a single sign:

```
det(A)  = Σ_σ sign(σ) · Π_i A[i, σ(i)]     — polynomial time
perm(A) = Σ_σ         Π_i A[i, σ(i)]     — #P-complete
```

A minimal formal difference produces an extreme difference in
computational tractability. The paper introduces the **computational
residue** as, provisionally, the holistic remainder a resource-bounded
agent is left with when it faces a combinatorially explosive object:
the part its tractable approximation cannot recover. In this demo the
approximation f_A is instantiated by the determinant itself — the
polynomial-time sibling — so the residue is Q = perm − det.

The paper also points to a steep tractability threshold for exact
permanent computation around n ≈ 15–18 on consumer hardware. The demo
reproduces the shape of that wall: the determinant's time stays flat
while the permanent's roughly doubles with every step in n, so where
the wall "bites" is only a matter of budget — a few more steps of n
turn seconds into hours.

## Run

```
pip install numpy
python residue.py
```

The script first verifies Ryser's algorithm against brute force for
n = 2..7, then times det (numpy) and perm (Ryser, O(n·2^n)) on random
0/1 matrices for n = 2..18 (median of repeated runs) and prints
perm, det, and Q = perm − det for each matrix.

## Measured results (this machine, 2027-01-01)

| n | det | perm (Ryser) | ratio | example Q = perm − det |
|---|---|---|---|---|
| 8 | 0.003 ms | 0.3 ms | ~1×10² | 14 |
| 12 | 0.003 ms | 6.9 ms | ~2×10³ | 109,062 |
| 15 | 0.004 ms | 104 ms | ~3×10⁴ | 29,975,280 |
| 18 | 0.006 ms | 446 ms | ~7×10⁴ | 30,039,801,036 |

Absolute times vary by machine; the robust part is the trend —
det stays in single-digit microseconds across the whole range while
perm grows exponentially, and Q (what the tractable sibling misses)
grows from nothing to tens of billions.

## Honest limits

- The original proposal describes itself as a **structural analogy** —
  "neither a formal proof nor a mechanistic theory of consciousness".
  This demo measures the complexity wall only. It validates nothing
  about consciousness, qualia, or minds.
- In the sequel, f_A is the agent's approximation in general; using
  det as f_A is this demo's concrete instantiation, chosen because det
  is the closest polynomial-time relative of perm.
- Ryser's algorithm is the standard exact method, not the fastest
  possible implementation; the threshold n where perm becomes
  impractical shifts with implementation and hardware. The exponential
  growth rate — the actual content of the "wall" — does not.
