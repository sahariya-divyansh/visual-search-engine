"""k-reciprocal re-ranking (Zhong et al., 2017).

Two images that are each among the other's k nearest neighbours ("k-reciprocal") are
much more likely to match than a one-way neighbour. For each image p:

1. R(p, k1): its k1-reciprocal neighbours, expanded with the (k1/2)-reciprocal sets of
   those neighbours when they overlap R(p, k1) by more than 2/3 (recovers positives
   that just missed the cut);
2. a sparse vector V_p with weights exp(-d(p, g)) on that set, normalised to sum 1,
   then averaged over p's k2 nearest neighbours (local query expansion);
3. the Jaccard distance between V_p and V_g, mixed with the original distance:
   d* = (1 - λ) d_J + λ d.

The paper's settings are k1 = 20, k2 = 6, λ = 0.3. Distances here are squared
Euclidean on L2-normalised vectors, scaled by each column's maximum as in the
authors' implementation. Cost is O(N^2) memory, fine for galleries of ~10^4.
"""

from __future__ import annotations

import numpy as np


def _k_reciprocal(initial_rank: np.ndarray, i: int, k: int) -> np.ndarray:
    forward = initial_rank[i, : k + 1]
    backward = initial_rank[forward, : k + 1]
    return forward[(backward == i).any(axis=1)]


def k_reciprocal_distance(x: np.ndarray, k1: int = 20, k2: int = 6, lam: float = 0.3) -> np.ndarray:
    """Re-ranked (N, N) distance matrix for a set ``x`` searched against itself."""
    n = len(x)
    dist = np.maximum(2.0 - 2.0 * (x @ x.T), 0).astype(np.float32)
    dist /= dist.max(axis=0, keepdims=True)
    initial_rank = np.argsort(dist, axis=1)

    v = np.zeros((n, n), np.float32)
    half = round(k1 / 2)
    for i in range(n):
        base = _k_reciprocal(initial_rank, i, k1)
        expanded = [base]
        for c in base:
            cand = _k_reciprocal(initial_rank, int(c), half)
            if len(np.intersect1d(cand, base)) > 2 / 3 * len(cand):
                expanded.append(cand)
        idx = np.unique(np.concatenate(expanded))
        w = np.exp(-dist[i, idx])
        v[i, idx] = w / w.sum()

    if k2 > 1:
        v = np.stack([v[initial_rank[i, :k2]].mean(axis=0) for i in range(n)])

    # Jaccard distance on the sparse V: sum_k min(V_ik, V_jk), via an inverted index.
    inverted = [np.flatnonzero(v[:, c]) for c in range(n)]
    jaccard = np.empty((n, n), np.float32)
    for i in range(n):
        overlap = np.zeros(n, np.float32)
        for c in np.flatnonzero(v[i]):
            rows = inverted[c]
            overlap[rows] += np.minimum(v[i, c], v[rows, c])
        jaccard[i] = 1.0 - overlap / (2.0 - overlap)  # rows of V sum to 1, so sum max = 2 - sum min
    return (1 - lam) * jaccard + lam * dist
