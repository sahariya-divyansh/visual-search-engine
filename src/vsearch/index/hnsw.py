"""Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2018).

A proximity graph in layers. Every vector is in layer 0; each layer up holds an
exponentially thinning random subset (level ~ floor(-ln U * mL), mL = 1/ln M), like a
skip list. A search greedily descends from the single top-layer entry point to
layer 0 and then runs a best-first search with a candidate list of size ``ef``.

Implemented as in the paper:
* INSERT (Algorithm 1), SEARCH-LAYER (Algorithm 2);
* neighbour selection by the heuristic of Algorithm 4: a candidate is linked only if it
  is closer to the new element than to every neighbour already chosen. This keeps
  links pointing in diverse directions, which is what lets the greedy search cross
  between clusters;
* M links per node on upper layers, Mmax0 = 2M on layer 0 (the paper's recommendation).

Pure Python + NumPy, so construction is slow (minutes for ~10^4-10^5 vectors), but the
algorithm, its recall/speed trade-off (``ef_search``) and its memory cost are real.
Distance is 1 - inner product (vectors are L2-normalised).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .base import Index


class HNSWIndex(Index):
    kind = "hnsw"

    def __init__(self, dim: int, m: int = 16, ef_construction: int = 100, ef_search: int = 64, seed: int = 0):
        super().__init__(dim)
        self.m, self.m0 = m, 2 * m
        self.ml = 1.0 / math.log(m)
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.rng = np.random.default_rng(seed)
        self.vectors = np.zeros((0, dim), np.float32)
        self.levels = np.zeros(0, np.int64)
        self.graph: list[dict[int, list[int]]] = []  # graph[level][node] -> neighbour ids
        self.entry, self.max_level = -1, -1
        self.distance_evals = 0

    # -- core ------------------------------------------------------------------------------------

    def _dist(self, q: np.ndarray, ids: list[int]) -> np.ndarray:
        self.distance_evals += len(ids)
        return 1.0 - self.vectors[ids] @ q

    def _search_layer(self, q: np.ndarray, entry: list[int], ef: int, level: int) -> list[tuple[float, int]]:
        """Algorithm 2. Returns up to ``ef`` (distance, id) pairs, nearest first."""
        layer = self.graph[level]
        visited = set(entry)
        d0 = self._dist(q, entry).tolist()
        candidates = list(zip(d0, entry, strict=True))  # min-heap on distance
        heapq.heapify(candidates)
        results = [(-d, i) for d, i in candidates]  # max-heap via negation
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)
        while candidates:
            dc, c = heapq.heappop(candidates)
            if dc > -results[0][0]:
                break  # every remaining candidate is further than the worst result
            fresh = [n for n in layer[c] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            worst = -results[0][0]
            for d, n in zip(self._dist(q, fresh).tolist(), fresh, strict=True):
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]
        return sorted((-d, i) for d, i in results)

    def _select(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Algorithm 4 (heuristic), without the optional candidate extension."""
        chosen: list[int] = []
        for d, c in candidates:  # nearest first
            if len(chosen) >= m:
                break
            if chosen:
                to_chosen = 1.0 - self.vectors[chosen] @ self.vectors[c]
                if (to_chosen < d).any():
                    continue  # c is better reached through an already chosen neighbour
            chosen.append(c)
        return chosen

    def _insert(self, idx: int) -> None:
        """Algorithm 1."""
        q = self.vectors[idx]
        level = int(-math.log(1.0 - self.rng.random()) * self.ml)
        self.levels[idx] = level
        while len(self.graph) <= level:
            self.graph.append({})
        if self.entry < 0:
            for lc in range(level + 1):
                self.graph[lc][idx] = []
            self.entry, self.max_level = idx, level
            return
        ep = [self.entry]
        for lc in range(self.max_level, level, -1):
            ep = [self._search_layer(q, ep, 1, lc)[0][1]]
        for lc in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, lc)
            neighbours = self._select(found, self.m)
            layer = self.graph[lc]
            layer[idx] = neighbours
            mmax = self.m0 if lc == 0 else self.m
            for n in neighbours:
                links = layer[n]
                links.append(idx)
                if len(links) > mmax:  # shrink n's connections with the same heuristic
                    d = (1.0 - self.vectors[links] @ self.vectors[n]).tolist()
                    layer[n] = self._select(sorted(zip(d, links, strict=True)), mmax)
            ep = [i for _, i in found]
        for lc in range(self.max_level + 1, level + 1):
            self.graph[lc][idx] = []
        if level > self.max_level:
            self.entry, self.max_level = idx, level

    # -- Index API -------------------------------------------------------------------------------

    def add(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float32)
        start = len(self.vectors)
        self.vectors = np.concatenate([self.vectors, x])
        self.levels = np.concatenate([self.levels, np.zeros(len(x), np.int64)])
        for i in range(start, start + len(x)):
            self._insert(i)
        self.ntotal = len(self.vectors)

    def search(self, q: np.ndarray, k: int, ef: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(q, np.float32))
        ef = max(ef or self.ef_search, k)
        scores = np.full((len(q), k), -np.inf, np.float32)
        ids = np.full((len(q), k), -1, np.int64)
        if self.entry < 0:
            return scores, ids
        for i, qi in enumerate(q):
            ep = [self.entry]
            for lc in range(self.max_level, 0, -1):
                ep = [self._search_layer(qi, ep, 1, lc)[0][1]]
            found = self._search_layer(qi, ep, ef, 0)[:k]
            scores[i, : len(found)] = [1.0 - d for d, _ in found]
            ids[i, : len(found)] = [j for _, j in found]
        return scores, ids

    @property
    def nbytes(self) -> int:
        links = sum(len(v) for layer in self.graph for v in layer.values())
        return self.vectors.nbytes + 4 * links  # int32 link ids, as in hnswlib

    def _state(self):
        arrays = {"vectors": self.vectors, "levels": self.levels}
        for lc, layer in enumerate(self.graph):
            nodes = np.array(sorted(layer), np.int64)
            sizes = np.array([len(layer[n]) for n in nodes], np.int64)
            arrays[f"l{lc}_nodes"] = nodes
            arrays[f"l{lc}_offsets"] = np.concatenate([[0], np.cumsum(sizes)])
            arrays[f"l{lc}_links"] = np.array([j for n in nodes for j in layer[n]], np.int64)
        params = {
            "dim": self.dim,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "entry": self.entry,
            "max_level": self.max_level,
            "num_layers": len(self.graph),
        }
        return params, arrays

    @classmethod
    def _from_state(cls, params, arrays):
        index = cls(params["dim"], params["m"], params["ef_construction"], params["ef_search"])
        index.vectors, index.levels = arrays["vectors"], arrays["levels"]
        index.entry, index.max_level = params["entry"], params["max_level"]
        for lc in range(params["num_layers"]):
            nodes, off, links = arrays[f"l{lc}_nodes"], arrays[f"l{lc}_offsets"], arrays[f"l{lc}_links"]
            index.graph.append({int(n): links[off[i] : off[i + 1]].tolist() for i, n in enumerate(nodes)})
        index.ntotal = len(index.vectors)
        return index
