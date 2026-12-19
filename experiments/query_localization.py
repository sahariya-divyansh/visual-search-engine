"""Table 6: does searching the *object* instead of the whole photo help?

CUB test split (classes 100-199, 5,924 images), zero-shot. Each image is a query against
all others. The query (and optionally the gallery) is cropped to a box from:

* nothing: the whole image, the baseline;
* SCDA: the most activated blob of the backbone's feature map, free, class-agnostic;
* detector: the highest-scoring "bird" box from my rtdet model (VOC-trained, ONNX,
  320 px), falling back to SCDA when it finds no bird, as the search engine does;
* ground truth: CUB's annotated box, an upper bound for any localiser.

"query only" crops the query and searches uncropped gallery images, which is what a
user cropping a photo does to a catalogue. "both" crops both sides the same way, which is
what an engine that indexes detected objects (Pinterest, Bing) does.

How a box becomes the square view the embedder sees (crop / square / letterbox, see
vsearch.data.images.box_region) is chosen first, on the validation classes (80-99) with
ground-truth boxes and the embedding fit on the training classes only.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CUB, FEATURES, ROOT, WEIGHTS, final_embedding, md_table, save_results, train_only_embedding

from vsearch.data.datasets import ImageRecord, load_cub
from vsearch.data.images import BOX_VIEWS, load_rgb
from vsearch.features.extractor import load_features
from vsearch.metrics import evaluate_retrieval

DEFAULT_DETECTOR = ROOT.parent / "realtime-object-detection" / "models" / "rtdet_mbv3_320.onnx"
SCALES = (1.0, 2**-0.5)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def scda_to_image(box: np.ndarray, hw: tuple[int, int], size: int = 256) -> np.ndarray:
    """Map a box in the 256 px evaluation view (short side -> 292, centre crop) back to the image."""
    h, w = hw
    short = round(size * 8 / 7)
    s = short / min(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    top, left = max(0, (nh - size) // 2), max(0, (nw - size) // 2)
    x1, y1, x2, y2 = (box + np.array([left, top, left, top])) / s
    return np.array([max(0, x1), max(0, y1), min(w, x2), min(h, y2)], np.float32)


def features_for(name: str, records: list[ImageRecord], threads: int, box_view: str) -> dict:
    """Descriptors of the boxed records, cached in features/<name>_<box_view>.npz with the boxes.

    Extracted at both scales so any embedding can use them; re-extracted when the boxes change
    (e.g. after retraining the detector)."""
    path = FEATURES / f"{name}_{box_view}.npz"
    boxes = np.array([r.box for r in records], np.float32)
    if path.exists():
        feats = load_features(path)
        if "boxes" in feats and np.allclose(feats["boxes"], boxes, atol=0.5):
            return feats
    from vsearch.features.extractor import Extractor, extract, save_features

    extractor = Extractor(WEIGHTS, threads=threads)
    feats = extract(extractor, records, scales=SCALES, use_boxes=True, box_view=box_view)
    feats["boxes"] = boxes
    save_features(path, feats, meta={"job": name, "box_view": box_view})
    return load_features(path)


def choose_box_view(final, full_all: dict, threads: int) -> tuple[str, dict, list]:
    """Pick the box view on validation classes, ground-truth boxes, train-only embedding."""
    key, labels = final.key, full_all["labels"]
    embed = train_only_embedding(final, full_all[key][labels < 80], labels[labels < 80])
    val = (labels >= 80) & (labels < 100)
    gallery, y = embed(full_all[key][val]), labels[val]
    records = load_cub(CUB, "val")
    row = {int(i): j for j, i in enumerate(full_all["ids"])}
    assert np.array_equal(np.array([row[r.id] for r in records]), np.nonzero(val)[0])
    scores, rows = {}, []
    for view in BOX_VIEWS:
        q = embed(features_for("cub_val_gtbox", records, threads, view)[key])
        scores[view] = evaluate_retrieval(q, y, gallery=gallery)
        rows.append([view, 100 * scores[view]["R@1"], 100 * scores[view]["MAP@R"]])
        print("val", rows[-1], flush=True)
    return max(scores, key=lambda v: scores[v]["MAP@R"]), scores, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()

    from vsearch.detect.proposals import OnnxDetector

    final = final_embedding()
    name, key, embed = final.name, final.key, final.embed
    records = load_cub(CUB, "test")
    labels = np.array([r.label for r in records])
    gt = np.array([r.box for r in records], np.float32)

    full_all = load_features(FEATURES / "cub_all.npz")
    view, val_scores, val_rows = choose_box_view(final, full_all, args.threads)
    print(f"box view chosen on validation: {view}", flush=True)
    row = {int(i): j for j, i in enumerate(full_all["ids"])}
    test_rows = np.array([row[r.id] for r in records])
    full = {k: v[test_rows] for k, v in full_all.items()}

    detector = OnnxDetector(args.detector, threads=1)  # two images at a time below

    def localise(r: ImageRecord):
        image = load_rgb(r.path)
        birds = [b for b in detector(image, threshold=0.2, max_boxes=20) if b.label == "bird"]
        return image.shape[:2], (max(birds, key=lambda b: b.score).box if birds else None)

    with ThreadPoolExecutor(2) as pool:
        located = list(pool.map(localise, records))
    scda = np.stack([scda_to_image(b, hw) for b, (hw, _) in zip(full["scda_box"], located, strict=True)])
    found = np.array([d is not None for _, d in located])
    det = np.stack([np.array(d, np.float32) if d is not None else s for (_, d), s in zip(located, scda, strict=True)])

    def boxed(boxes):
        return [ImageRecord(r.id, r.path, r.label, tuple(map(float, b))) for r, b in zip(records, boxes, strict=True)]

    feats = {
        "whole image": full,
        "SCDA box": features_for("cub_test_scdabox", boxed(scda), args.threads, view),
        "detector box": features_for("cub_test_detbox", boxed(det), args.threads, view),
        "ground-truth box": features_for("cub_test_gtbox", records, args.threads, view),
    }
    emb = {k: embed(v[key]) for k, v in feats.items()}
    loc = {
        "SCDA box": iou(scda, gt),
        "detector box": iou(det, gt),
        "ground-truth box": np.ones(len(gt)),
    }
    results = {
        "embedding": name,
        "detector": str(args.detector.name),
        "detector_found_bird": float(found.mean()),
        "box_view": view,
        "box_view_validation": val_scores,
        "methods": {},
    }
    rows = []
    for method, e in emb.items():
        q_only = evaluate_retrieval(e, labels, gallery=emb["whole image"])
        both = evaluate_retrieval(e, labels)
        m = {"query_only": q_only, "both": both}
        if method in loc:
            m["mean_iou_vs_gt"] = float(loc[method].mean())
            m["corloc@0.5"] = float((loc[method] >= 0.5).mean())
        results["methods"][method] = m
        rows.append(
            [
                method,
                f"{m['mean_iou_vs_gt']:.2f}" if method in loc else "-",
                f"{100 * m['corloc@0.5']:.1f}" if method in loc else "-",
                100 * q_only["R@1"],
                100 * q_only["MAP@R"],
                100 * both["R@1"],
                100 * both["MAP@R"],
            ]
        )
        print(rows[-1], flush=True)
    table = md_table(
        [
            "query region",
            "IoU vs GT",
            "IoU>=0.5 %",
            "R@1 (query only)",
            "MAP@R (query only)",
            "R@1 (both)",
            "MAP@R (both)",
        ],
        rows,
    )
    table += (
        f"\n\nEmbedding: {name}. Boxes are turned into views with `{view}`. The detector found a bird in"
        f" {100 * found.mean():.1f}% of the test images (SCDA box used otherwise).\n\n"
        "Box view, chosen on the validation classes (ground-truth boxes, query only, embedding fit on 0-79):\n\n"
    )
    table += md_table(["box view", "R@1", "MAP@R"], val_rows)
    save_results("query_localization", results, table)


if __name__ == "__main__":
    main()
