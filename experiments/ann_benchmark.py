"""Table 4: approximate nearest neighbour search on real embeddings.

Database: the final embedding of every CUB and Caltech-101 image (20,497 vectors).
Queries: the 1,000 synthetic phone-photo queries (not in the database).
Ground truth: exact inner-product search. Latency is per query, one query at a time,
single-threaded (OMP/BLAS threads = 1), as a serving process would issue them.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"  # before NumPy loads: latency is per query on one core
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import FEATURES, final_embedding, md_table, save_results

from vsearch.features.extractor import load_features
from vsearch.index.flat import FlatIndex
from vsearch.index.hnsw import HNSWIndex
from vsearch.index.ivf import IVFFlatIndex, IVFPQIndex


def recall(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth, strict=True)]))


def timed_search(index, queries: np.ndarray, k: int, **kw) -> tuple[np.ndarray, float]:
    ids = np.empty((len(queries), k), np.int64)
    t = time.perf_counter()
    for i, q in enumerate(queries):
        ids[i] = index.search(q[None], k, **kw)[1][0]
    return ids, 1000 * (time.perf_counter() - t) / len(queries)


def main() -> None:
    final = final_embedding()
    name, key, embed = final.name, final.key, final.embed
    db = embed(
        np.concatenate([load_features(FEATURES / "cub_all.npz")[key], load_features(FEATURES / "caltech.npz")[key]])
    )
    queries = embed(load_features(FEATURES / "caltech_queries.npz")[key])
    n, dim = db.shape
    nlist = int(4 * np.sqrt(n))
    flat = FlatIndex(dim)
    flat.add(db)
    truth, flat_ms = timed_search(flat, queries, 10)
    rows = [["Flat (exact)", "", flat.nbytes / n, 1.0, 1.0, flat_ms, 0.0]]
    results = {"embedding": name, "n": n, "dim": dim, "configs": []}

    def report(label, params, index, build_s, **kw):
        ids, ms = timed_search(index, queries, 10, **kw)
        r1, r10 = recall(ids, truth, 1), recall(ids, truth, 10)
        rows.append([label, params, index.nbytes / n, r1, r10, ms, build_s])
        results["configs"].append(
            {
                "index": label,
                "params": params,
                "bytes_per_vector": index.nbytes / n,
                "recall@1": r1,
                "recall@10": r10,
                "ms_per_query": ms,
                "build_s": build_s,
            }
        )
        print(rows[-1], flush=True)

    t = time.perf_counter()
    ivf = IVFFlatIndex(dim, nlist)
    ivf.train(db)
    ivf.add(db)
    build = time.perf_counter() - t
    for nprobe in (1, 4, 16, 64):
        ivf.nprobe = nprobe
        report("IVF-Flat", f"nlist={nlist}, nprobe={nprobe}", ivf, build)

    for m in [m for m in (16, 64) if dim % m == 0 and dim // m >= 2]:  # sub-vectors of 2+ dimensions
        for refine in (0, 10):
            t = time.perf_counter()
            pq = IVFPQIndex(dim, nlist, m=m, nprobe=16, refine=refine)
            pq.train(db)
            pq.add(db)
            report(
                "IVF-PQ",
                f"m={m} ({m} B codes), nprobe=16" + (f", refine x{refine}" if refine else ""),
                pq,
                time.perf_counter() - t,
            )

    t = time.perf_counter()
    hnsw = HNSWIndex(dim, m=16, ef_construction=100)
    hnsw.add(db)
    build = time.perf_counter() - t
    for ef in (16, 32, 64, 128):
        report("HNSW", f"M=16, efC=100, ef={ef}", hnsw, build, ef=ef)

    table = md_table(
        ["index", "parameters", "bytes/vector", "recall@1", "recall@10", "ms/query", "build s"],
        [[r[0], r[1], f"{r[2]:.0f}", f"{r[3]:.3f}", f"{r[4]:.3f}", f"{r[5]:.2f}", f"{r[6]:.1f}"] for r in rows],
    )
    save_results(
        "ann_benchmark", results, f"{n:,} vectors, {dim}-d ({name}); 1,000 queries; single thread.\n\n" + table
    )


if __name__ == "__main__":
    main()
