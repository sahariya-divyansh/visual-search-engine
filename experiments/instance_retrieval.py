"""Table 5: instance retrieval ("find this exact picture") with synthetic phone photos.

Gallery: Caltech-101 (8,709 images). Queries: 1,000 degraded photos of gallery images,
half "view" (partial, perspective, lighting, blur, JPEG), half "in-scene" (the picture
covers 25-60% of another gallery image used as the background). Metric: is the source image
ranked first (R@1) / in the top 10 (R@10)? In-scene queries are also searched with the box of
the pasted picture (the user's click), turned into a view with the engine's box view and with a
plain centre crop; view queries have no box.

Then spatial verification (RootSIFT + RANSAC) of the top 20 results of the deployed
embedding, as the engine does it. Two thresholds on the RANSAC inlier count: candidates
with at least 15 inliers move to the top (re-ranking; fixed, not tuned), and candidates
with at least `exact` inliers get the "exact match" badge. The badge threshold is chosen
on half the queries (at most 1% of them may get a badge on an image that is not in the
photo) and checked on the other half. Also measured: what verification costs per query.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CALTECH, DATA, FEATURES, final_embedding, md_table, save_results

from vsearch.data.datasets import load_caltech101
from vsearch.data.images import crop, load_rgb
from vsearch.engine import BOX_VIEW
from vsearch.features.extractor import load_features
from vsearch.features.whitening import Whitening, l2n
from vsearch.metrics import rank
from vsearch.rerank.geometric import extract_local, verify

TOP = 20
RERANK_INLIERS = 15
BADGE_THRESHOLDS = (15, 20, 30, 40, 50, 60, 80, 100)
WORKERS = int(os.environ.get("OMP_NUM_THREADS", 2))  # parallel SIFT; one OpenCV thread each


def r_at(ranked: np.ndarray, truth: np.ndarray, k: int, mask=None) -> float:
    hit = (ranked[:, :k] == truth[:, None]).any(axis=1)
    return float(hit[mask].mean() if mask is not None else hit.mean())


def verification_inliers(queries: list[dict], gallery_records, ranked: np.ndarray, use_box: bool, tag: str):
    """RANSAC inlier counts for every (query, candidate) pair, cached on disk."""
    cache = FEATURES / f"instance_inliers_top{ranked.shape[1]}_{tag}.npz"
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["ranked"], ranked):
            return z["inliers"], float(z["verify_ms"])

    def query_local(q):
        image = load_rgb(q["path"])
        return extract_local(crop(image, q["box"]) if use_box and q["variant"] == "in_scene" else image)

    with ThreadPoolExecutor(WORKERS) as pool:
        q_local = list(pool.map(query_local, queries))
        needed = sorted(set(ranked.ravel().tolist()))
        g_local = dict(
            zip(needed, pool.map(lambda i: extract_local(load_rgb(gallery_records[i].path)), needed), strict=True)
        )
        inliers = np.array(
            list(pool.map(lambda qi: [verify(q_local[qi], g_local[int(c)]) for c in ranked[qi]], range(len(queries))))
        )
    # latency: the first 50 queries again, sequentially on one thread
    t = time.perf_counter()
    for qi in range(50):
        for c in ranked[qi]:
            verify(q_local[qi], g_local[int(c)])
    verify_ms = 1000 * (time.perf_counter() - t) / 50
    np.savez(cache, ranked=ranked, inliers=inliers, verify_ms=verify_ms)
    return inliers, verify_ms


def rerank_verified(ranked: np.ndarray, inliers: np.ndarray, threshold: int) -> np.ndarray:
    """Candidates with enough inliers move to the top (most inliers first); the rest keep their order."""
    ok = inliers >= threshold
    out = np.empty_like(ranked)
    for i in range(len(ranked)):
        order = sorted(range(ranked.shape[1]), key=lambda j: (not ok[i, j], -inliers[i, j] if ok[i, j] else 0, j))
        out[i] = ranked[i, order]
    return out


def badge_metrics(inliers: np.ndarray, present: np.ndarray, same_class: np.ndarray, threshold: int) -> dict[str, float]:
    badge = inliers >= threshold
    wrong = badge & ~present
    return {
        "badged": float(badge.any(axis=1).mean()),
        "source_badged": float((badge & present).any(axis=1).mean()),
        "wrong_badge": float(wrong.any(axis=1).mean()),
        "wrong_in_source_class": float((wrong & same_class).sum() / max(wrong.sum(), 1)),
    }


def main() -> None:
    cv2.setNumThreads(1)
    queries = json.loads((DATA / "instance_queries" / "queries.json").read_text())
    truth = np.array([q["source"] for q in queries])
    variant = np.array([q["variant"] for q in queries])
    background = np.array([-1 if q["background"] is None else q["background"] for q in queries])
    gallery_records = load_caltech101(CALTECH)
    g_labels = np.array([r.label for r in gallery_records])
    g_feats = load_features(FEATURES / "caltech.npz")
    # "view" queries have no box (searched whole); in-scene ones are cut to the pasted picture
    # with the engine's box view (letterbox) or with a plain centre crop
    query_sets = {
        "whole image": load_features(FEATURES / "caltech_queries.npz"),
        f"box, {BOX_VIEW}": load_features(FEATURES / "caltech_queries_box.npz"),
        "box, centre crop": load_features(FEATURES / "caltech_queries_box_crop.npz"),
    }

    final = final_embedding()
    name, key, embed = final.name, final.key, final.embed
    pca = Whitening.pca(g_feats["gem"], dim=512, shrinkage=0.1)  # unsupervised, learned on the database itself
    recipes = {
        "GeM": ("gem", l2n),
        "GeM + PCA-w (gallery)": ("gem", pca.apply),  # unsupervised, fit on the gallery
        f"final: {name}": (key, embed),
    }
    embeddings = {
        label: (fn(g_feats[k]), {qname: fn(qs[k]) for qname, qs in query_sets.items()})
        for label, (k, fn) in recipes.items()
    }
    results, rows = {}, []
    for label, (g, qsets) in embeddings.items():
        entry = {}
        for qname, q in qsets.items():
            ranked = rank(q, g, TOP)
            m = {f"R@{k} {v}": r_at(ranked, truth, k, variant == v) for k in (1, 10) for v in ("view", "in_scene")}
            entry[qname] = m
            rows.append(
                [
                    label,
                    qname,
                    100 * m["R@1 view"],
                    100 * m["R@10 view"],
                    100 * m["R@1 in_scene"],
                    100 * m["R@10 in_scene"],
                ]
            )
        results[label] = entry
        print(rows[-3:], flush=True)

    # spatial verification on top of the deployed embedding, as the engine runs it
    label = f"final: {name}"
    g, qsets = embeddings[label]
    tune = (np.arange(len(queries)) // 2) % 2 == 0  # half the queries, balanced over variants
    verification = {"embedding": label, "candidates": TOP, "rerank_inliers": RERANK_INLIERS}
    engine_path = f"box, {BOX_VIEW}"
    for tag, (qname, q) in zip(("whole", "box", "box_crop"), qsets.items(), strict=True):
        use_box = qname != "whole image"
        ranked = rank(q, g, TOP)
        inliers, verify_ms = verification_inliers(queries, gallery_records, ranked, use_box, tag)
        reranked = rerank_verified(ranked, inliers, RERANK_INLIERS)
        m = {f"R@1 {v}": r_at(reranked, truth, 1, variant == v) for v in ("view", "in_scene")}
        m["verify_ms_per_query_single_thread"] = verify_ms
        rows.append(
            [f"{label} + verification of top {TOP}", qname, 100 * m["R@1 view"], "", 100 * m["R@1 in_scene"], ""]
        )
        # A badge is wrong when the image is not in the photo. In-scene queries contain two
        # gallery images: the pasted object and the background picture.
        present = (ranked == truth[:, None]) | (ranked == background[:, None])
        same = g_labels[ranked] == g_labels[truth][:, None]
        m["badge_sweep"] = {
            t: {
                "all": badge_metrics(inliers, present, same, t),
                "tune": badge_metrics(inliers[tune], present[tune], same[tune], t),
            }
            for t in BADGE_THRESHOLDS
        }
        if qname == engine_path:  # the product path: the user picks a region, the engine letterboxes it
            sweep = m["badge_sweep"]
            chosen = next(
                (t for t in BADGE_THRESHOLDS if sweep[t]["tune"]["wrong_badge"] <= 0.01), BADGE_THRESHOLDS[-1]
            )
            held_out = badge_metrics(inliers[~tune], present[~tune], same[~tune], chosen)
            m.update({"chosen_badge_inliers": chosen, "held_out_half": held_out})
            sweep_rows = [
                [t, *(100 * v["all"][k] for k in ("badged", "source_badged", "wrong_badge", "wrong_in_source_class"))]
                for t, v in sweep.items()
            ]
            box_ms = verify_ms
        verification[qname] = m
    results["verification"] = verification

    table = md_table(["embedding", "query", "R@1 view", "R@10 view", "R@1 in-scene", "R@10 in-scene"], rows)
    table += (
        f"\n\nVerification moves candidates with at least {RERANK_INLIERS} RANSAC inliers to the top. "
        "The exact-match badge needs more. Badge threshold on the query-box lists, all 1,000 queries:\n\n"
    )
    table += md_table(
        [
            "min inliers",
            "queries with a badge %",
            "source badged %",
            "wrong image badged %",
            "wrong badges in the source's class %",
        ],
        sweep_rows,
    )
    table += (
        f"\n\nChosen on half the queries: {chosen} inliers (smallest threshold that badges a wrong image for at most "
        f"1% of them). On the other half: {100 * held_out['wrong_badge']:.1f}% wrong, "
        f"source badged for {100 * held_out['source_badged']:.1f}%. Matching and RANSAC cost {box_ms:.0f} ms per "
        f"query on one core for {TOP} candidates, with all local features precomputed (latency.py measures the "
        "whole stage in the engine)."
    )
    save_results("instance_retrieval", results, table)


if __name__ == "__main__":
    main()
