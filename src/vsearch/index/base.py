"""Common interface for every index.

All indexes search by inner product on L2-normalised vectors (cosine similarity),
return ``(scores, ids)`` sorted best-first, and report their memory footprint, so
they can be compared on equal terms (see ``experiments/ann_benchmark.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k of a (Q, N) score matrix, sorted descending. Pads with -inf / -1 when N < k."""
    q, n = scores.shape
    if n < k:
        scores = np.concatenate([scores, np.full((q, k - n), -np.inf, scores.dtype)], axis=1)
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-vals, axis=1)
    ids = np.take_along_axis(part, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    ids[~np.isfinite(vals)] = -1
    return vals, ids


class Index:
    kind: ClassVar[str] = "base"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.ntotal = 0

    @property
    def is_trained(self) -> bool:
        return True

    def train(self, x: np.ndarray) -> None:  # optional: only quantised indexes need training
        pass

    def add(self, x: np.ndarray) -> None:
        raise NotImplementedError

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @property
    def nbytes(self) -> int:
        """Bytes used by the stored database (codes, vectors, graph), excluding Python overhead."""
        raise NotImplementedError

    # persistence -------------------------------------------------------------------------------
    def _state(self) -> tuple[dict, dict[str, np.ndarray]]:
        raise NotImplementedError

    @classmethod
    def _from_state(cls, params: dict, arrays: dict[str, np.ndarray]) -> Index:
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        params, arrays = self._state()
        np.savez(path, _params=np.array(json.dumps({"kind": self.kind, **params})), **arrays)


def load_index(path: str | Path) -> Index:
    from .flat import FlatIndex
    from .hnsw import HNSWIndex
    from .ivf import IVFFlatIndex, IVFPQIndex

    kinds = {c.kind: c for c in (FlatIndex, IVFFlatIndex, IVFPQIndex, HNSWIndex)}
    with np.load(path, allow_pickle=False) as f:
        params = json.loads(str(f["_params"]))
        arrays = {k: f[k] for k in f.files if k != "_params"}
    return kinds[params.pop("kind")]._from_state(params, arrays)
