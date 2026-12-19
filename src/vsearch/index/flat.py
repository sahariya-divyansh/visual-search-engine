"""Exact search: one blocked matrix product. The ground truth for every ANN index."""

from __future__ import annotations

import numpy as np

from .base import Index, top_k


class FlatIndex(Index):
    kind = "flat"

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.vectors = np.zeros((0, dim), np.float32)

    def add(self, x: np.ndarray) -> None:
        self.vectors = np.concatenate([self.vectors, np.asarray(x, np.float32)])
        self.ntotal = len(self.vectors)

    def search(self, q: np.ndarray, k: int, block: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(q, np.float32))
        scores, ids = [], []
        for s in range(0, len(q), block):
            v, i = top_k(q[s : s + block] @ self.vectors.T, k)
            scores.append(v)
            ids.append(i)
        return np.concatenate(scores), np.concatenate(ids)

    @property
    def nbytes(self) -> int:
        return self.vectors.nbytes

    def _state(self):
        return {"dim": self.dim}, {"vectors": self.vectors}

    @classmethod
    def _from_state(cls, params, arrays):
        index = cls(params["dim"])
        index.add(arrays["vectors"])
        return index
