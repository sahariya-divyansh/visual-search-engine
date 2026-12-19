"""Build a searchable index directory from a gallery of images.

index_dir/
    config.json    what is where, and how it was built
    embedder.onnx  the model that embeds queries (must be the one that embedded the gallery)
    index.npz      the ANN index over gallery embeddings
    gallery.json   id -> path, label, class name
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from .data.datasets import ImageRecord
from .data.images import iter_batches, prepare
from .engine import Embedder
from .index.base import Index
from .index.flat import FlatIndex
from .index.hnsw import HNSWIndex
from .index.ivf import IVFFlatIndex, IVFPQIndex

log = logging.getLogger(__name__)


def make_index(kind: str, dim: int, n: int) -> Index:
    nlist = int(max(16, min(1024, 4 * np.sqrt(n))))  # ~4 sqrt(N) lists, the usual Faiss rule of thumb
    if kind == "flat":
        return FlatIndex(dim)
    if kind == "hnsw":
        return HNSWIndex(dim, m=16, ef_construction=100, ef_search=64)
    if kind == "ivf_flat":
        return IVFFlatIndex(dim, nlist, nprobe=max(1, nlist // 16))
    if kind == "ivf_pq":
        return IVFPQIndex(dim, nlist, m=dim // 16 if dim % 16 == 0 else 8, nprobe=max(1, nlist // 16), refine=4)
    raise ValueError(f"unknown index kind {kind!r}")


def embed_gallery(embedder: Embedder, records: list[ImageRecord], batch_size: int = 32) -> np.ndarray:
    chunks, t0 = [], time.perf_counter()
    paths = [r.path for r in records]
    for batch in iter_batches(paths, batch_size, lambda image, i: prepare(image, embedder.size)):
        chunks.append(embedder.embed_batch(batch)[0])
        done = sum(len(c) for c in chunks)
        if done % (batch_size * 25) == 0 or done == len(paths):
            log.info("embedded %d/%d (%.1f img/s)", done, len(paths), done / (time.perf_counter() - t0))
    return np.concatenate(chunks)


def build_index_dir(
    embedder_path: str | Path,
    records: list[ImageRecord],
    root: str | Path,
    out: str | Path,
    kind: str = "hnsw",
    vectors: np.ndarray | None = None,
    threads: int | None = None,
) -> Path:
    out, root = Path(out), Path(root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    embedder = Embedder(embedder_path, threads=threads)
    if vectors is None:
        vectors = embed_gallery(embedder, records)
    index = make_index(kind, vectors.shape[1], len(vectors))
    t0 = time.perf_counter()
    index.train(vectors)
    index.add(vectors)
    log.info(
        "built %s over %d vectors in %.1f s (%.1f MB)",
        kind,
        len(vectors),
        time.perf_counter() - t0,
        index.nbytes / 2**20,
    )
    index.save(out / "index.npz")
    if Path(embedder_path).resolve() != (out / "embedder.onnx").resolve():
        shutil.copy(embedder_path, out / "embedder.onnx")
    gallery = [
        {"id": i, "path": str(Path(r.path).resolve().relative_to(root)), "label": r.label, "class_name": r.class_name}
        for i, r in enumerate(records)
    ]
    (out / "gallery.json").write_text(json.dumps(gallery))
    config = {
        "embedder": "embedder.onnx",
        "index": "index.npz",
        "gallery": "gallery.json",
        "root": str(root),
        "kind": kind,
        "size": len(records),
        "dim": int(vectors.shape[1]),
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return out
