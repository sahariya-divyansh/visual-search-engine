"""Retrieval metrics.

* Recall@K: the fraction of queries with at least one correct result in the top K.
  The usual metric of the deep metric learning papers.
* MAP@R (Musgrave et al., *A Metric Learning Reality Check*): for a query with R
  relevant items, average precision over the top R results. It rewards the whole
  ranking, not only the first hit, so it moves when Recall@1 saturates.
* mAP: classic average precision over the full ranking.

Queries are excluded from their own ranking (leave-one-out) when ``exclude_self`` is set.
"""

from __future__ import annotations

import numpy as np


def rank(queries: np.ndarray, gallery: np.ndarray, k: int, exclude_self: bool = False, block: int = 1024):
    """Top-k gallery indices by inner product, (Q, k). Blocked so the full matrix is never built."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), block):
        sim = queries[s : s + block] @ gallery.T
        if exclude_self:
            rows = np.arange(sim.shape[0])
            sim[rows, rows + s] = -np.inf
        part = np.argpartition(-sim, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sim, part, axis=1), axis=1)
        out[s : s + block] = np.take_along_axis(part, order, axis=1)
    return out


def recall_at_k(ranked_labels: np.ndarray, query_labels: np.ndarray, ks=(1, 2, 4, 8)) -> dict[str, float]:
    hits = ranked_labels == query_labels[:, None]
    return {f"R@{k}": float(hits[:, :k].any(axis=1).mean()) for k in ks}


def map_at_r(ranked_labels: np.ndarray, query_labels: np.ndarray, num_relevant: np.ndarray) -> float:
    """``ranked_labels`` must hold at least max(R) columns."""
    scores = np.empty(len(query_labels))
    for i, (row, label, r) in enumerate(zip(ranked_labels, query_labels, num_relevant, strict=True)):
        hits = row[:r] == label
        precision = np.cumsum(hits) / np.arange(1, r + 1)
        scores[i] = (precision * hits).sum() / r
    return float(scores.mean())


def average_precision(hits: np.ndarray, num_relevant: int) -> float:
    if num_relevant == 0:
        return 0.0
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / num_relevant)


def evaluate_retrieval(
    embeddings: np.ndarray, labels: np.ndarray, gallery: np.ndarray | None = None, ks=(1, 2, 4, 8)
) -> dict[str, float]:
    """Leave-one-out retrieval within one labelled set (the CUB / CARS / SOP protocol).

    ``gallery``, if given, is an alternative version of the same items to search in (row i
    is item i, e.g. after database-side augmentation); item i is still excluded from its own results.
    """
    counts = np.bincount(labels)
    num_relevant = counts[labels] - 1
    depth = int(max(num_relevant.max(), max(ks)))
    ranked = rank(embeddings, embeddings if gallery is None else gallery, depth, exclude_self=True)
    ranked_labels = labels[ranked]
    return {**recall_at_k(ranked_labels, labels, ks), "MAP@R": map_at_r(ranked_labels, labels, num_relevant)}


def evaluate_distance(dist: np.ndarray, labels: np.ndarray, ks=(1, 2, 4, 8)) -> dict[str, float]:
    """Same metrics from a precomputed (N, N) distance matrix (smaller is closer), self excluded."""
    d = dist.astype(np.float32, copy=True)
    np.fill_diagonal(d, np.inf)
    counts = np.bincount(labels)
    num_relevant = counts[labels] - 1
    depth = int(max(num_relevant.max(), max(ks)))
    part = np.argpartition(d, depth, axis=1)[:, :depth]
    ranked = np.take_along_axis(part, np.argsort(np.take_along_axis(d, part, axis=1), axis=1), axis=1)
    ranked_labels = labels[ranked]
    return {**recall_at_k(ranked_labels, labels, ks), "MAP@R": map_at_r(ranked_labels, labels, num_relevant)}
