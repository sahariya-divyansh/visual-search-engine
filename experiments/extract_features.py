"""Extract every descriptor variant once; all other experiments read the cache.

    python experiments/extract_features.py [--threads 4] [--only cub_all ...]

Existing outputs are kept unless a job is named with --only, which re-extracts it.

Jobs:
  cub_all              all 11,788 CUB images, centre view, scales 1 and 1/sqrt(2)
  cub_trainval_aug     CUB train+val classes, 4 random augmented views each (training data for the head)
  caltech              Caltech-101 gallery (8,709 images), centre view, both scales
  caltech_queries      1,000 synthetic phone-photo queries of Caltech images (generated here, saved to disk)
  caltech_queries_box  the in-scene queries cut to the pasted picture (the user's box), with the
                       engine's box view; caltech_queries_box_crop: the same with a plain centre crop

(query_localization.py extracts its own boxed CUB features.)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CALTECH, CUB, DATA, FEATURES, WEIGHTS

from vsearch.data.datasets import ImageRecord, load_caltech101, load_cub
from vsearch.data.synthetic import phone_photo
from vsearch.engine import BOX_VIEW  # the box view the search engine uses for queries
from vsearch.features.extractor import Extractor, extract, save_features

log = logging.getLogger("extract")
QUERY_DIR = DATA / "instance_queries"


def make_instance_queries(gallery: list[ImageRecord], n: int = 1000, seed: int = 0) -> list[dict]:
    """Half "view" queries (degraded partial view), half "in-scene" (pasted into another image)."""
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sources = rng.choice(len(gallery), n, replace=False)
    queries = []
    for qi, src in enumerate(sources):
        image = cv2.imread(str(gallery[src].path))
        variant = "view" if qi % 2 == 0 else "in_scene"
        background, other = None, None
        if variant == "in_scene":
            other = int(rng.integers(len(gallery)))
            while other == src:
                other = int(rng.integers(len(gallery)))
            background = cv2.resize(cv2.imread(str(gallery[other].path)), (640, 480))
        photo, box = phone_photo(image, rng, background)
        path = QUERY_DIR / f"{qi:04d}.jpg"
        cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
        queries.append(
            {"query": qi, "path": str(path), "source": int(src), "variant": variant, "box": box, "background": other}
        )
    (QUERY_DIR / "queries.json").write_text(json.dumps(queries, indent=1))
    return queries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    extractor = Extractor(WEIGHTS, threads=args.threads)
    FEATURES.mkdir(exist_ok=True)

    def run(name: str, records, **kw) -> None:
        if args.only and name not in args.only:
            return
        out = FEATURES / f"{name}.npz"
        if out.exists() and not args.only:
            log.info("%s exists, skipping", out)
            return
        log.info("%s: %d images %s", name, len(records), kw)
        save_features(out, extract(extractor, records, **kw), meta={"job": name, **kw})

    cub = load_cub(CUB, "all")
    run("cub_all", cub, scales=(1.0, 2**-0.5))
    run("cub_trainval_aug", load_cub(CUB, "trainval"), views=4, seed=0)

    gallery = load_caltech101(CALTECH)
    run("caltech", gallery, scales=(1.0, 2**-0.5))
    if not args.only or {"caltech_queries", "caltech_queries_box", "caltech_queries_box_crop"} & set(args.only):
        qfile = QUERY_DIR / "queries.json"
        queries = json.loads(qfile.read_text()) if qfile.exists() else make_instance_queries(gallery)
        records = [ImageRecord(q["query"], Path(q["path"]), q["source"]) for q in queries]
        run("caltech_queries", records, scales=(1.0, 2**-0.5))
        # the user's box around the pasted picture; "view" queries are searched whole (no box)
        boxed = [
            ImageRecord(
                q["query"], Path(q["path"]), q["source"], tuple(q["box"]) if q["variant"] == "in_scene" else None
            )
            for q in queries
        ]
        run("caltech_queries_box", boxed, use_boxes=True, scales=(1.0, 2**-0.5), box_view=BOX_VIEW)
        run("caltech_queries_box_crop", boxed, use_boxes=True, scales=(1.0, 2**-0.5), box_view="crop")


if __name__ == "__main__":
    main()
