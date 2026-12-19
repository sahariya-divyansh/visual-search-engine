"""Figure for Table 5: the strongest "wrong" exact-match badges, side by side with the source.

Reads the inlier counts cached by instance_retrieval.py (query-box lists) and writes
assets/near_duplicates.jpg: six pairs (query source | wrongly badged image) above the
badge threshold, spread over the range of inlier counts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CALTECH, DATA, FEATURES

from vsearch.data.datasets import load_caltech101

ROOT = Path(__file__).resolve().parents[1]
TILE = (240, 180)  # w, h
MIN_INLIERS = 60
PAIRS = 6


def tile(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    s = min(TILE[0] / w, TILE[1] / h)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((TILE[1], TILE[0], 3), 255, np.uint8)
    y, x = (TILE[1] - img.shape[0]) // 2, (TILE[0] - img.shape[1]) // 2
    out[y : y + img.shape[0], x : x + img.shape[1]] = img
    return out


def main() -> None:
    gallery = load_caltech101(CALTECH)
    queries = json.loads((DATA / "instance_queries" / "queries.json").read_text())
    z = np.load(FEATURES / "instance_inliers_top20_box.npz")
    ranked, inliers = z["ranked"], z["inliers"]
    truth = np.array([q["source"] for q in queries])
    background = np.array([-1 if q["background"] is None else q["background"] for q in queries])
    present = (ranked == truth[:, None]) | (ranked == background[:, None])

    qi, cand = np.nonzero((inliers >= MIN_INLIERS) & ~present)
    wrong = [(int(inliers[i, j]), truth[i], ranked[i, j]) for i, j in zip(qi, cand, strict=True)]
    wrong.sort(reverse=True)
    picked = wrong[:: max(1, len(wrong) // PAIRS)][:PAIRS]

    rows = []
    for n, src, other in picked:
        label = np.full((28, 2 * TILE[0] + 8, 3), 255, np.uint8)
        text = f"{gallery[src].class_name}: {n} inliers"
        cv2.putText(label, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        pair = np.hstack([tile(gallery[src].path), np.full((TILE[1], 8, 3), 255, np.uint8), tile(gallery[other].path)])
        rows.append(np.vstack([label, pair]))
    grid = np.vstack(
        [np.hstack([rows[i], np.full_like(rows[i][:, :16], 255), rows[i + 1]]) for i in range(0, len(rows), 2)]
    )
    out = ROOT / "assets" / "near_duplicates.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out} ({len(picked)} pairs)")


if __name__ == "__main__":
    main()
