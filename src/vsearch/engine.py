"""The search engine: query photo (+ optional region) -> ranked gallery images.

    proposals = engine.propose(image)                 # detector boxes + SCDA box
    results, timing = engine.search(image, box=proposals[0].box, verify=True)

Stages, each optional after the first two:
1. crop to the query region and embed (ONNX ResNet-50 + GeM + whitening/head);
2. approximate nearest neighbours in the index (HNSW, IVF-PQ or exact);
3. αQE: re-query with the expanded descriptor;
4. spatial verification of the top results (RootSIFT + RANSAC); verified results are
   promoted and flagged as exact matches, the rest keep their similarity order.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data.images import box_region, center_crop, crop, load_rgb, resize_short
from .detect.proposals import OnnxDetector, Proposal
from .index.base import Index, load_index
from .ort_session import open_session
from .rerank.geometric import LocalFeatures, extract_local, verify
from .rerank.qe import alpha_qe

# How a query box becomes the square the embedder sees; chosen on CUB validation classes in
# experiments/query_localization.py (Table 6). See data.images.box_region.
BOX_VIEW = "letterbox"

# RANSAC inliers needed for the "exact match" flag. Lower counts still re-rank, but
# near-duplicates in a gallery (the same person against the same wall, the same cartoon
# re-posted) reach 15-100 inliers. Chosen on half the queries of Table 5 for at most 1%
# wrong flags; see experiments/instance_retrieval.py.
EXACT_INLIERS = 100


@dataclass
class SearchResult:
    rank: int
    id: int
    score: float
    path: str
    label: int
    class_name: str
    inliers: int | None = None
    exact_match: bool = False


def prepare_with_transform(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """``prepare`` that also returns how to map view pixels back to the image."""
    short = round(size * 8 / 7)
    scale = short / min(image.shape[:2])
    resized = resize_short(image, short)
    top, left = max(0, (resized.shape[0] - size) // 2), max(0, (resized.shape[1] - size) // 2)
    return center_crop(resized, size), scale, (top, left)


def mask_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x1, y1, x2, y2) of a (h, w) mask, in mask cells; the whole map if empty."""
    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class Embedder:
    def __init__(self, path: str | Path, threads: int | None = None) -> None:
        self.session = open_session(path, threads)
        self.size = int(self.session.get_inputs()[0].shape[1])
        self.dim = int(self.session.get_outputs()[0].shape[1])

    def embed_batch(self, views: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        emb, mask = self.session.run(None, {"images": np.ascontiguousarray(views)})
        return emb, mask

    def embed(self, image: np.ndarray, box=None) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """One image (RGB) -> (embedding (d,), SCDA box in image pixels)."""
        origin = np.zeros(2)
        if box is not None:
            image, offset = box_region(image, box, BOX_VIEW)
            origin = np.array(offset, dtype=float)
        view, scale, (top, left) = prepare_with_transform(image, self.size)
        emb, mask = self.embed_batch(view[None])
        cells = np.array(mask_box(mask[0]), dtype=float)  # x1, y1, x2, y2 in mask cells
        in_view = cells * (self.size / mask.shape[1]) + np.array([left, top, left, top])
        x1, y1, x2, y2 = (in_view / scale + np.tile(origin, 2)).tolist()
        return emb[0], (x1, y1, x2, y2)


class SearchEngine:
    def __init__(
        self,
        embedder: Embedder,
        index: Index,
        gallery: list[dict],
        detector: OnnxDetector | None = None,
        root: Path | None = None,
        cache_size: int = 512,
        exact_inliers: int = EXACT_INLIERS,
    ) -> None:
        self.embedder, self.index, self.gallery, self.detector = embedder, index, gallery, detector
        self.root = root
        self.exact_inliers = exact_inliers
        self._local_cache: OrderedDict[int, LocalFeatures] = OrderedDict()
        self.cache_size = cache_size
        # SIFT extraction releases the GIL, so the query's and the candidates' local
        # features are extracted in parallel.
        self._pool = ThreadPoolExecutor(os.cpu_count() or 1, thread_name_prefix="local-features")

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        detector: str | Path | None = None,
        threads: int | None = None,
        root: str | Path | None = None,
    ) -> SearchEngine:
        """``root`` overrides the gallery image directory recorded at build time (e.g. inside a container)."""
        index_dir = Path(index_dir)
        config = json.loads((index_dir / "config.json").read_text())
        embedder = Embedder(index_dir / config["embedder"], threads)
        index = load_index(index_dir / config["index"])
        gallery = json.loads((index_dir / config["gallery"]).read_text())
        det = OnnxDetector(detector, threads) if detector else None
        return cls(embedder, index, gallery, det, root=Path(root or config.get("root", ".")))

    def _image_path(self, i: int) -> Path:
        path = Path(self.gallery[i]["path"])
        return path if path.is_absolute() or self.root is None else self.root / path

    def _gallery_local(self, ids: list[int]) -> list[LocalFeatures]:
        """Local features of gallery images: from the LRU cache, the rest extracted in parallel."""
        found = {i: self._local_cache[i] for i in ids if i in self._local_cache}
        missing = [i for i in dict.fromkeys(ids) if i not in found]
        fresh = self._pool.map(lambda i: extract_local(load_rgb(self._image_path(i))), missing)
        found.update(zip(missing, fresh, strict=True))
        for i in ids:
            self._local_cache[i] = found[i]
            self._local_cache.move_to_end(i)
        while len(self._local_cache) > self.cache_size:
            self._local_cache.popitem(last=False)
        return [found[i] for i in ids]

    def propose(self, image: np.ndarray, threshold: float = 0.35) -> list[Proposal]:
        out = self.detector(image, threshold) if self.detector is not None else []
        _, scda = self.embedder.embed(image)
        out.append(Proposal(tuple(float(v) for v in scda), 1.0, "salient region", "scda"))
        return out

    def search(
        self,
        image: np.ndarray,
        box=None,
        k: int = 20,
        expand: bool = False,
        verify_top: int = 0,
        min_inliers: int = 15,
        exact_inliers: int | None = None,
        expand_n: int = 10,
        expand_alpha: float = 3.0,
    ) -> tuple[list[SearchResult], dict[str, float]]:
        """Search with the whole ``image`` or the ``box`` (x1, y1, x2, y2) in it.

        ``expand`` re-queries with αQE over the top ``expand_n`` hits, weighted by
        similarity to the power ``expand_alpha``. ``verify_top`` runs spatial verification on that many results and
        moves those with at least ``min_inliers`` RANSAC inliers to the front; those with
        at least ``exact_inliers`` (default: the engine's) are flagged as exact matches.
        """
        timing: dict[str, float] = {}
        t = time.perf_counter()
        q, _ = self.embedder.embed(image, box)
        timing["embed_ms"] = 1000 * (time.perf_counter() - t)

        t = time.perf_counter()
        depth = max(k, verify_top)
        scores, ids = self.index.search(q[None], depth)
        if expand:
            top = ids[0][ids[0] >= 0][:expand_n]
            vecs = self._vectors(top)
            if vecs is not None and len(top):
                q2 = alpha_qe(q[None], vecs, np.arange(len(top))[None], n=len(top), alpha=expand_alpha)
                scores, ids = self.index.search(q2, depth)
        timing["search_ms"] = 1000 * (time.perf_counter() - t)

        results = [
            SearchResult(
                r,
                int(i),
                float(s),
                self.gallery[i]["path"],
                int(self.gallery[i]["label"]),
                self.gallery[i]["class_name"],
            )
            for r, (s, i) in enumerate(zip(scores[0], ids[0], strict=True))
            if i >= 0
        ]
        if verify_top:
            t = time.perf_counter()
            query_job = self._pool.submit(extract_local, crop(image, box) if box is not None else image)
            candidates = self._gallery_local([res.id for res in results[:verify_top]])
            query_local = query_job.result()
            for res, local in zip(results[:verify_top], candidates, strict=True):
                res.inliers = verify(query_local, local)
                res.exact_match = res.inliers >= (self.exact_inliers if exact_inliers is None else exact_inliers)

            def order(r: SearchResult) -> tuple:  # verified first (by inliers), the rest by similarity
                ok = (r.inliers or 0) >= min_inliers
                return (not ok, -(r.inliers or 0) if ok else 0, r.rank)

            results.sort(key=order)
            timing["verify_ms"] = 1000 * (time.perf_counter() - t)
        for r, res in enumerate(results):
            res.rank = r
        return results[:k], timing

    def _vectors(self, ids: np.ndarray) -> np.ndarray | None:
        for attr in ("vectors", "refine_vectors"):
            store = getattr(self.index, attr, None)
            if store is not None and len(store):
                if attr == "vectors" and hasattr(self.index, "offsets"):  # IVF-Flat keeps them sorted by list
                    pos = np.empty(len(self.index.ids), np.int64)
                    pos[self.index.ids] = np.arange(len(self.index.ids))
                    return store[pos[ids]]
                return store[ids]
        return None


def results_to_json(results: list[SearchResult]) -> list[dict]:
    return [asdict(r) for r in results]
