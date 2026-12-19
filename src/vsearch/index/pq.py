"""Product quantisation (Jégou, Douze, Schmid, 2011), the compression inside Faiss's IVFPQ.

A D-dimensional vector is cut into ``m`` sub-vectors and each is replaced by the id
of its nearest centroid in a 256-entry sub-codebook: D float32 numbers become ``m``
bytes. Search never decompresses the database. For a query q, a table
``T[j, c] = q_j . codebook_j[c]`` is computed once (m x 256 dot products), and then
the inner product with any database vector is the sum of ``m`` table lookups
(asymmetric distance computation, ADC: the query stays exact, only the database is
quantised).
"""

from __future__ import annotations

import numpy as np

from .kmeans import assign, kmeans


class ProductQuantizer:
    def __init__(self, dim: int, m: int, nbits: int = 8) -> None:
        if dim % m:
            raise ValueError(f"dim {dim} is not divisible by m={m}")
        if nbits != 8:
            raise ValueError("only 8-bit codes (uint8) are supported")
        self.dim, self.m, self.ksub = dim, m, 2**nbits
        self.dsub = dim // m
        self.codebooks = np.zeros((m, self.ksub, self.dsub), np.float32)

    def _sub(self, x: np.ndarray, j: int) -> np.ndarray:
        return x[:, j * self.dsub : (j + 1) * self.dsub]

    def train(self, x: np.ndarray, iters: int = 20, seed: int = 0) -> None:
        for j in range(self.m):
            self.codebooks[j] = kmeans(np.ascontiguousarray(self._sub(x, j)), self.ksub, iters, seed + j)

    def encode(self, x: np.ndarray) -> np.ndarray:
        codes = np.empty((len(x), self.m), np.uint8)
        for j in range(self.m):
            codes[:, j] = assign(np.ascontiguousarray(self._sub(x, j)), self.codebooks[j])[0]
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.concatenate([self.codebooks[j][codes[:, j]] for j in range(self.m)], axis=1)

    def ip_tables(self, q: np.ndarray) -> np.ndarray:
        """(Q, D) queries -> (Q, m, 256) tables of sub-vector inner products."""
        q = np.atleast_2d(q).reshape(len(np.atleast_2d(q)), self.m, self.dsub)
        return np.einsum("qmd,mkd->qmk", q, self.codebooks, optimize=True)

    def adc(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approximate inner products of one query (table (m, 256)) with N codes (N, m)."""
        return table[np.arange(self.m), codes].sum(axis=1)
