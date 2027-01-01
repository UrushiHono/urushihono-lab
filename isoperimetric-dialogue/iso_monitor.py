"""
Isoperimetric dialogue-state monitor.

Implements an isoperimetric dialogue-state control law.
  (see README.md for the mechanism and its stated limits)

Idea in one paragraph:
  Build a Semantic Proximity Graph (SPG) over recent utterances:
  nodes are utterances, edge weights are ReLU(cosine similarity) of their
  embeddings, sparsified by mutual k-NN. Compute the Fiedler value
  lambda_1 (second-smallest eigenvalue of the graph Laplacian).
  By the Cheeger inequality, lambda_1/2 <= h(G) <= sqrt(2*lambda_1),
  so a small lambda_1 certifies that the dialogue graph is nearly split
  into isolated clusters: the conversation is "stuck".
    RED    lambda_1 == 0      -> forced reinitialization
                                 (keep only the largest connected component:
                                  intentional forgetting)
    YELLOW 0 < lambda_1 <= th -> inject an epsilon-orthogonal concept
    GREEN  lambda_1 > th      -> no intervention

The embedder is pluggable. The default CharNGramEmbedder is an offline,
deterministic stand-in (character n-gram TF-IDF) so the demo runs anywhere;
replace it with a real sentence-embedding model for serious use.

theta is a placeholder. The original proposal leaves theta undefined
("needs calibration"); treat every numeric threshold here as uncalibrated.
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque

import numpy as np


# --------------------------------------------------------------------------
# Embedders
# --------------------------------------------------------------------------

class CharNGramEmbedder:
    """Deterministic offline embedder: character n-gram TF-IDF."""

    def __init__(self, ngram_range=(2, 3)):
        self.ngram_range = ngram_range
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None

    def _ngrams(self, text: str) -> list[str]:
        text = re.sub(r"\s+", "", text.lower())
        lo, hi = self.ngram_range
        grams = []
        for n in range(lo, hi + 1):
            grams.extend(text[i:i + n] for i in range(len(text) - n + 1))
        return grams

    def fit(self, texts: list[str]) -> "CharNGramEmbedder":
        df: Counter = Counter()
        for t in texts:
            df.update(set(self._ngrams(t)))
        self.vocab_ = {g: i for i, g in enumerate(sorted(df))}
        n_docs = max(len(texts), 1)
        self.idf_ = np.array(
            [math.log((1 + n_docs) / (1 + df[g])) + 1.0 for g in self.vocab_]
        )
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.vocab_)))
        for r, t in enumerate(texts):
            for g, c in Counter(self._ngrams(t)).items():
                if g in self.vocab_:
                    X[r, self.vocab_[g]] = c
        X *= self.idf_
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms


# --------------------------------------------------------------------------
# SPG construction and spectral quantities
# --------------------------------------------------------------------------

def build_spg(embeddings: np.ndarray, k: int = 3) -> np.ndarray:
    """Semantic Proximity Graph: ReLU(cosine) weights + mutual k-NN."""
    n = len(embeddings)
    if n == 0:
        return np.zeros((0, 0))
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, 0.0)
    W = np.maximum(sim, 0.0)  # ReLU
    if n > 1:
        k_eff = min(k, n - 1)
        mask = np.zeros_like(W, dtype=bool)
        topk = np.argsort(-W, axis=1)[:, :k_eff]
        for i in range(n):
            mask[i, topk[i]] = True
        W = np.where(mask & mask.T, W, 0.0)  # mutual k-NN only
    return W


def fiedler_value(W: np.ndarray) -> float:
    """Second-smallest eigenvalue of the graph Laplacian (0 if undefined)."""
    n = len(W)
    if n < 2:
        return 0.0
    L = np.diag(W.sum(axis=1)) - W
    vals = np.linalg.eigvalsh(L)
    return float(max(vals[1], 0.0))


def cheeger_bounds(lam: float) -> tuple[float, float]:
    """Cheeger inequality: lambda_1/2 <= h(G) <= sqrt(2*lambda_1)."""
    return lam / 2.0, math.sqrt(2.0 * lam)


def connected_components(W: np.ndarray) -> list[list[int]]:
    n = len(W)
    seen = [False] * n
    comps: list[list[int]] = []
    for s in range(n):
        if seen[s]:
            continue
        comp, q = [], deque([s])
        seen[s] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in np.nonzero(W[u] > 0)[0]:
                if not seen[v]:
                    seen[v] = True
                    q.append(int(v))
        comps.append(comp)
    return comps


def classify(lam: float, theta: float) -> str:
    if lam <= 1e-9:
        return "RED"
    if lam <= theta:
        return "YELLOW"
    return "GREEN"


# --------------------------------------------------------------------------
# Monitor
# --------------------------------------------------------------------------

class IsoMonitor:
    """Sliding-window dialogue monitor following the article's control law."""

    def __init__(self, theta: float = 0.08, k: int = 3, window: int = 12,
                 embedder=None):
        self.theta = theta
        self.k = k
        self.window = window
        self.embedder = embedder or CharNGramEmbedder()
        self.texts: list[str] = []

    def add(self, text: str) -> dict:
        self.texts.append(text)
        if len(self.texts) > self.window:
            self.texts = self.texts[-self.window:]
        X = self.embedder.fit(self.texts).transform(self.texts)
        W = build_spg(X, k=self.k)
        lam = fiedler_value(W)
        lo, hi = cheeger_bounds(lam)
        state = classify(lam, self.theta)
        action = "none"
        if state == "RED" and len(self.texts) >= 2:
            comps = connected_components(W)
            largest = max(comps, key=len)
            if len(largest) < len(self.texts):
                # Forced reinitialization: intentional forgetting.
                self.texts = [self.texts[i] for i in sorted(largest)]
                action = f"reinitialize: kept largest component ({len(largest)} utterances)"
        elif state == "YELLOW":
            action = "inject epsilon-orthogonal concept (hook for caller)"
        return {
            "lambda1": round(lam, 6),
            "cheeger_h_range": (round(lo, 6), round(hi, 6)),
            "state": state,
            "action": action,
            "window_size": len(self.texts),
        }


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

def demo() -> None:
    print("== Flowing dialogue (topics keep connecting) ==")
    m = IsoMonitor()
    for t in [
        "猫は窓の外を見ている",
        "窓の外では雨が降り始めた",
        "雨の日は家で音楽を聴くのが好きだ",
        "音楽といえば昨日新しい曲を作った",
        "その曲は雨の音をサンプルに使っている",
        "サンプリングは著作権の話にもつながる",
    ]:
        print(" ", m.add(t))

    print("\n== Stuck dialogue (two clusters never connect) ==")
    m = IsoMonitor()
    for t in [
        "株価は今日も下がった",
        "株価の下落が止まらない",
        "今日の株価はさらに下がった",
        "猫が膝の上で寝ている",
        "猫の寝息が聞こえる",
        "膝の上の猫が夢を見ている",
    ]:
        print(" ", m.add(t))


if __name__ == "__main__":
    demo()
