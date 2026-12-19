"""Inverted-file indexes (IVF): search only the lists closest to the query.

The database is partitioned by a k-means coarse quantiser with ``nlist`` centroids;
each vector lives in the list of its nearest centroid. A query scores the
centroids, visits the ``nprobe`` best lists and ignores the rest, which trades a
little recall for a ``nlist / nprobe`` cut in work. Lists are stored CSR-style
(one sorted array plus offsets), as in Faiss.

* ``IVFFlatIndex`` keeps full vectors in the lists.
* ``IVFPQIndex`` keeps product-quantised codes of the *residual* x - c, where c is the
  list centroid (Faiss's IVFADC). For inner products this decomposes neatly:
  q.x ~ q.c + q.r_hat, and q.r_hat is m table lookups with a table that does not
  depend on the list. An optional exact re-ranking of the top candidates
  (``refine``) recovers most of the precision PQ loses, at the cost of keeping the
  original vectors on disk.
"""

from __future__ import annotations

import numpy as np

from .base import Index, top_k
from .kmeans import assign, kmeans
from .pq import ProductQuantizer


class _IVFBase(Index):
    def __init__(self, dim: int, nlist: int, nprobe: int = 8) -> None:
        super().__init__(dim)
        self.nlist, self.nprobe = nlist, nprobe
        self.centroids: np.ndarray | None = None
        self.offsets = np.zeros(nlist + 1, np.int64)
        self.ids = np.zeros(0, np.int64)

    @property
    def is_trained(self) -> bool:
        return self.centroids is not None

    def _train_coarse(self, x: np.ndarray, seed: int = 0) -> None:
        self.centroids = kmeans(x, self.nlist, seed=seed)

    def _arrange(self, labels: np.ndarray, payload: np.ndarray, ids: np.ndarray) -> np.ndarray:
        order = np.argsort(labels, kind="stable")
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=self.nlist))])
        self.ids = ids[order]
        return payload[order]

    def _probe(self, q: np.ndarray) -> np.ndarray:
        assert self.centroids is not None, "train() first"
        nprobe = min(self.nprobe, self.nlist)
        return np.argpartition(-(q @ self.centroids.T), nprobe - 1, axis=1)[:, :nprobe]

    def list_sizes(self) -> np.ndarray:
        return np.diff(self.offsets)


class IVFFlatIndex(_IVFBase):
    kind = "ivf_flat"

    def __init__(self, dim: int, nlist: int, nprobe: int = 8) -> None:
        super().__init__(dim, nlist, nprobe)
        self.vectors = np.zeros((0, dim), np.float32)
        self._labels = np.zeros(0, np.int64)

    def train(self, x: np.ndarray) -> None:
        self._train_coarse(np.asarray(x, np.float32))

    def add(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float32)
        labels = assign(x, self.centroids)[0]
        all_x = np.concatenate([self._unsorted(), x])
        self._labels = np.concatenate([self._labels, labels])
        self.vectors = self._arrange(self._labels, all_x, np.arange(len(all_x)))
        self.ntotal = len(all_x)

    def _unsorted(self) -> np.ndarray:
        if not len(self.ids):
            return np.zeros((0, self.dim), np.float32)
        out = np.empty_like(self.vectors)
        out[self.ids] = self.vectors
        return out

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(q, np.float32))
        lists = self._probe(q)
        scores = np.full((len(q), k), -np.inf, np.float32)
        ids = np.full((len(q), k), -1, np.int64)
        for i, (qi, li) in enumerate(zip(q, lists, strict=True)):
            rows = np.concatenate([np.arange(self.offsets[c], self.offsets[c + 1]) for c in li])
            if len(rows):
                v, j = top_k((self.vectors[rows] @ qi)[None], k)
                scores[i], ids[i] = v[0], np.where(j[0] >= 0, self.ids[rows][np.maximum(j[0], 0)], -1)
        return scores, ids

    @property
    def nbytes(self) -> int:
        return self.vectors.nbytes + self.ids.nbytes + (self.centroids.nbytes if self.centroids is not None else 0)

    def _state(self):
        return {"dim": self.dim, "nlist": self.nlist, "nprobe": self.nprobe}, {
            "centroids": self.centroids,
            "vectors": self.vectors,
            "ids": self.ids,
            "offsets": self.offsets,
            "labels": self._labels,
        }

    @classmethod
    def _from_state(cls, params, arrays):
        index = cls(params["dim"], params["nlist"], params["nprobe"])
        index.centroids, index.vectors, index.ids = arrays["centroids"], arrays["vectors"], arrays["ids"]
        index.offsets, index._labels = arrays["offsets"], arrays["labels"]
        index.ntotal = len(index.ids)
        return index


class IVFPQIndex(_IVFBase):
    kind = "ivf_pq"

    def __init__(self, dim: int, nlist: int, m: int, nprobe: int = 8, refine: int = 0) -> None:
        super().__init__(dim, nlist, nprobe)
        self.pq = ProductQuantizer(dim, m)
        self.codes = np.zeros((0, m), np.uint8)
        self.refine = refine  # re-rank this many x k ADC candidates with exact vectors (0 = off)
        self.refine_vectors: np.ndarray | None = None

    def train(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float32)
        self._train_coarse(x)
        labels = assign(x, self.centroids)[0]
        self.pq.train(x - self.centroids[labels])

    def add(self, x: np.ndarray) -> None:
        if self.ntotal:
            raise NotImplementedError("IVFPQIndex is built in one add() call")
        x = np.asarray(x, np.float32)
        labels = assign(x, self.centroids)[0]
        codes = self.pq.encode(x - self.centroids[labels])
        self.codes = self._arrange(labels, codes, np.arange(len(x)))
        self.ntotal = len(x)
        if self.refine:
            self.refine_vectors = x

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(q, np.float32))
        lists = self._probe(q)
        tables = self.pq.ip_tables(q)
        coarse = q @ self.centroids.T
        depth = k * self.refine if self.refine and self.refine_vectors is not None else k
        scores = np.full((len(q), k), -np.inf, np.float32)
        ids = np.full((len(q), k), -1, np.int64)
        for i, li in enumerate(lists):
            parts, rows = [], []
            for c in li:
                lo, hi = self.offsets[c], self.offsets[c + 1]
                if hi > lo:
                    parts.append(coarse[i, c] + self.pq.adc(tables[i], self.codes[lo:hi]))
                    rows.append(np.arange(lo, hi))
            if not parts:
                continue
            approx, rows_ = np.concatenate(parts), np.concatenate(rows)
            v, j = top_k(approx[None], min(depth, len(approx)))
            cand = self.ids[rows_[j[0][j[0] >= 0]]]
            if depth > k:  # exact re-ranking of the ADC shortlist
                v, j = top_k((self.refine_vectors[cand] @ q[i])[None], k)
                sel = j[0] >= 0
                scores[i, : sel.sum()], ids[i, : sel.sum()] = v[0][sel], cand[j[0][sel]]
            else:
                n = min(k, len(cand))
                scores[i, :n], ids[i, :n] = v[0][:n], cand[:n]
        return scores, ids

    @property
    def nbytes(self) -> int:
        extra = self.refine_vectors.nbytes if self.refine_vectors is not None else 0
        return self.codes.nbytes + self.ids.nbytes + self.centroids.nbytes + self.pq.codebooks.nbytes + extra

    def _state(self):
        arrays = {
            "centroids": self.centroids,
            "codebooks": self.pq.codebooks,
            "codes": self.codes,
            "ids": self.ids,
            "offsets": self.offsets,
        }
        if self.refine_vectors is not None:
            arrays["refine_vectors"] = self.refine_vectors
        return {
            "dim": self.dim,
            "nlist": self.nlist,
            "m": self.pq.m,
            "nprobe": self.nprobe,
            "refine": self.refine,
        }, arrays

    @classmethod
    def _from_state(cls, params, arrays):
        index = cls(params["dim"], params["nlist"], params["m"], params["nprobe"], params["refine"])
        index.centroids, index.pq.codebooks = arrays["centroids"], arrays["codebooks"]
        index.codes, index.ids, index.offsets = arrays["codes"], arrays["ids"], arrays["offsets"]
        index.refine_vectors = arrays.get("refine_vectors")
        index.ntotal = len(index.ids)
        return index
