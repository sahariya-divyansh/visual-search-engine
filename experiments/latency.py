"""Table 7: end-to-end query latency of the search engine, stage by stage.

Runs the real serving path (ONNX embedder, index, re-ranking) on the built demo index,
with the synthetic phone photos as queries. Reports p50 / p95 per stage for each
configuration, on a given number of onnxruntime threads.

    python experiments/latency.py --index index/demo \
        --detector ../realtime-object-detection/models/rtdet_mbv3_320.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, md_table, save_results

from vsearch.data.images import load_rgb
from vsearch.engine import SearchEngine

CONFIGS = {
    "global search": {"expand": False, "verify_top": 0},
    "+ αQE": {"expand": True, "verify_top": 0},
    "+ spatial verification (top 20)": {"expand": False, "verify_top": 20},
}
VERIFY = "+ spatial verification (top 20)"


def pct(values: list[float]) -> str:
    return f"{np.percentile(values, 50):.1f} / {np.percentile(values, 95):.1f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index/demo")
    p.add_argument("--detector")
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    engine = SearchEngine.load(args.index, detector=args.detector, threads=args.threads)
    meta = json.loads((DATA / "instance_queries" / "queries.json").read_text())[: args.queries]
    images = [load_rgb(q["path"]) for q in meta]
    for image in images[:5]:  # warm up sessions and caches
        engine.search(image, k=10)

    results: dict = {
        "threads": args.threads,
        "queries": len(images),
        "index": engine.index.kind,
        "gallery": len(engine.gallery),
    }
    rows = []
    if engine.detector is not None:
        times = []
        for image in images:
            t = time.perf_counter()
            engine.propose(image)
            times.append(1000 * (time.perf_counter() - t))
        results["propose_ms"] = times
        rows.append(["proposals (detector + SCDA box)", pct(times), "", "", "", pct(times)])

    def timed(name: str, cfg: dict) -> None:
        stages: dict[str, list[float]] = {"embed_ms": [], "search_ms": [], "verify_ms": [], "total": []}
        for image in images:
            t = time.perf_counter()
            _, timing = engine.search(image, k=20, **cfg)
            stages["total"].append(1000 * (time.perf_counter() - t))
            for k in ("embed_ms", "search_ms", "verify_ms"):
                if k in timing:
                    stages[k].append(timing[k])
        results[name] = stages
        rows.append(
            [
                name,
                "",
                pct(stages["embed_ms"]),
                pct(stages["search_ms"]),
                pct(stages["verify_ms"]) if stages["verify_ms"] else "-",
                pct(stages["total"]),
            ]
        )
        print(rows[-1], flush=True)

    for name, cfg in CONFIGS.items():
        engine._local_cache.clear()  # cold: candidates' local features are extracted on demand
        timed(name, cfg)
    # Warm: every candidate's local features already in memory, as with a long-running
    # service's cache, or features stored at index time.
    engine.cache_size = len(engine.gallery)
    for image in images:
        engine.search(image, k=20, **CONFIGS[VERIFY])
    timed(VERIFY + ", gallery features cached", CONFIGS[VERIFY])

    table = md_table(["configuration", "proposals", "embed", "search + αQE", "verify", "total"], rows)
    caption = (
        f"Milliseconds, p50 / p95 over {len(images)} queries; {len(engine.gallery):,}-image "
        f"{engine.index.kind} index; onnxruntime with {args.threads} threads on a 4-core CPU."
    )
    save_results("latency", results, f"{caption}\n\n{table}")


if __name__ == "__main__":
    main()
