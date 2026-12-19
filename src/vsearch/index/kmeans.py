"""k-means (Lloyd's algorithm with k-means++ seeding), in NumPy.

Used for the IVF coarse quantiser and for every product-quantiser sub-codebook.
Distances use ||x||^2 - 2 x.c + ||c||^2 so each iteration is one matrix product.
Empty clusters are re-seeded by splitting the largest one, as Faiss does.
"""

from __future__ import annotations

import numpy as np


def assign(x: np.ndarray, centroids: np.ndarray, block: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid of each row: (labels, squared distances)."""
    c_norm = (centroids**2).sum(axis=1)
    labels = np.empty(len(x), np.int64)
    dists = np.empty(len(x), np.float32)
    for s in range(0, len(x), block):
        xb = x[s : s + block]
        d = c_norm[None, :] - 2.0 * (xb @ centroids.T)
        labels[s : s + block] = d.argmin(axis=1)
        dists[s : s + block] = np.maximum(d[np.arange(len(xb)), labels[s : s + block]] + (xb**2).sum(axis=1), 0)
    return labels, dists


def kmeans_plus_plus(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centroids = np.empty((k, x.shape[1]), x.dtype)
    centroids[0] = x[rng.integers(len(x))]
    d2 = ((x - centroids[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        centroids[i] = x[rng.choice(len(x), p=probs)]
        d2 = np.minimum(d2, ((x - centroids[i]) ** 2).sum(axis=1))
    return centroids


def kmeans(
    x: np.ndarray, k: int, iters: int = 20, seed: int = 0, max_points: int = 256 * 1024, tol: float = 1e-4
) -> np.ndarray:
    """Returns (k, D) centroids. At most ``max_points`` rows are used for training."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if len(x) < k:
        raise ValueError(f"need at least k={k} points to train, got {len(x)}")
    rng = np.random.default_rng(seed)
    if len(x) > max_points:
        x = x[rng.choice(len(x), max_points, replace=False)]
    # k-means++ is O(N k); on large k a random subsample seeds it well enough
    seed_pool = x if len(x) <= 50 * k else x[rng.choice(len(x), 50 * k, replace=False)]
    centroids = kmeans_plus_plus(seed_pool, k, rng)
    prev = np.inf
    for _ in range(iters):
        labels, dists = assign(x, centroids)
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centroids, dtype=np.float64)
        np.add.at(sums, labels, x)
        nonempty = counts > 0
        centroids[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        for empty in np.flatnonzero(~nonempty):
            big = int(np.argmax(counts))
            noise = rng.normal(scale=1e-3, size=x.shape[1]).astype(np.float32)
            centroids[empty], centroids[big] = centroids[big] + noise, centroids[big] - noise
            counts[empty] = counts[big] = counts[big] // 2
        inertia = float(dists.mean())
        if prev - inertia < tol * prev:
            break
        prev = inertia
    return centroids
