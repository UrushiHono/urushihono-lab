"""
Computational residue — the determinant / permanent tractability wall.

The residue is quantified as Q(X) = perm(X) - f_A(X), where f_A is
the agent's tractable approximation.

The determinant and the permanent differ by a single sign:

    det(A)  = sum over permutations sigma of sign(sigma) * prod A[i, sigma(i)]
    perm(A) = sum over permutations sigma of              prod A[i, sigma(i)]

Yet det is computable in polynomial time and perm is #P-complete.
What remains — the part of the whole that a resource-bounded agent
cannot recover with its tractable approximation f_A — is the
"computational residue". The original proposal points to a steep
tractability threshold for exact permanent computation around
n = 15-18 on consumer hardware.

Here f_A is instantiated by the determinant itself (the polynomial-time
sibling), so Q = perm - det. This demo MEASURES the wall: it times both
quantities on random 0/1 matrices for n = 2..18. It does not test any
claim about consciousness; the author himself states the paper is a
structural analogy, neither a formal proof nor a mechanistic theory.
"""

from __future__ import annotations

import itertools
import time

import numpy as np


# --------------------------------------------------------------------------
# Permanent via Ryser's formula: O(n * 2^n)
#   perm(A) = (-1)^n * sum_{S subseteq columns} (-1)^|S| prod_i sum_{j in S} A[i,j]
# Column sums for all subsets are built by DP over the lowest set bit.
# --------------------------------------------------------------------------

def perm_ryser(A: np.ndarray) -> float:
    n = A.shape[0]
    N = 1 << n
    colsum = np.zeros((N, n), dtype=np.float64)
    for s in range(1, N):
        low = s & (-s)
        j = low.bit_length() - 1
        colsum[s] = colsum[s ^ low] + A[:, j]
    prod = np.prod(colsum[1:], axis=1)
    # parity of popcount for s = 1..N-1, built by DP
    parity = np.zeros(N, dtype=np.int64)
    for s in range(1, N):
        parity[s] = parity[s >> 1] ^ (s & 1)
    signs = np.where(parity[1:] % 2 == 0, 1.0, -1.0) * ((-1) ** n)
    return float(np.dot(signs, prod))


def perm_bruteforce(A: np.ndarray) -> float:
    """Reference implementation for small n (verification only)."""
    n = A.shape[0]
    total = 0.0
    for sigma in itertools.permutations(range(n)):
        p = 1.0
        for i in range(n):
            p *= A[i, sigma[i]]
        total += p
    return total


# --------------------------------------------------------------------------
# Timing helpers
# --------------------------------------------------------------------------

def median_time(fn, min_reps: int, target_seconds: float = 0.2) -> float:
    """Median wall time of fn(); repeat until target_seconds elapsed
    (at least min_reps times) so microsecond timings are meaningful."""
    times = []
    start_all = time.perf_counter()
    while len(times) < min_reps or (time.perf_counter() - start_all) < target_seconds:
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
        if len(times) >= 2000:
            break
    return float(np.median(times))


# --------------------------------------------------------------------------
# Main experiment
# --------------------------------------------------------------------------

def main() -> None:
    # correctness check on small matrices first
    rng = np.random.default_rng(42)
    for n in range(2, 8):
        A = rng.integers(0, 2, size=(n, n)).astype(np.float64)
        assert abs(perm_ryser(A) - perm_bruteforce(A)) < 1e-6, f"perm mismatch at n={n}"
    print("correctness check: Ryser == brute force for n=2..7  OK\n")

    print(f"{'n':>3} {'det (ms)':>10} {'perm (ms)':>12} {'ratio':>10} "
          f"{'perm':>10} {'det':>8} {'Q=perm-det':>12}")
    print("-" * 72)
    for n in range(2, 19):
        rng = np.random.default_rng(1000 + n)
        A = rng.integers(0, 2, size=(n, n)).astype(np.float64)

        det_val = float(np.linalg.det(A))
        perm_val = perm_ryser(A)
        q = perm_val - det_val

        det_t = median_time(lambda: np.linalg.det(A), min_reps=50)
        perm_reps = 3 if n <= 16 else 1
        perm_t = median_time(lambda: perm_ryser(A), min_reps=perm_reps,
                             target_seconds=0.0)
        ratio = perm_t / det_t if det_t > 0 else float("inf")
        print(f"{n:>3} {det_t*1e3:>10.3f} {perm_t*1e3:>12.1f} {ratio:>10.0f} "
              f"{perm_val:>10.0f} {det_val:>8.0f} {q:>12.0f}")


if __name__ == "__main__":
    main()
