"""vsearch command line.

    vsearch export  --weights weights/resnet50_imagenet.pt --whitening artifacts/whitening.npz \
                    --out artifacts/embedder.onnx
    vsearch build   --embedder artifacts/embedder.onnx --gallery cub=data/CUB_200_2011 \
                    --gallery caltech101=data/101_ObjectCategories --index ivf_flat --out index/demo
    vsearch search  --index index/demo --image photo.jpg [--box x1,y1,x2,y2] [--verify 20] [--expand]
    vsearch serve   --index index/demo [--detector models/rtdet_mbv3_320.onnx] [--port 8000]

Training-time work (descriptor benchmarks, the learned head) lives in ``experiments/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path


def _records(spec: str, split: str):
    """``KIND=PATH`` -> image records. KIND is cub, caltech101 or folder (class = parent directory)."""
    from .data.datasets import ImageRecord, load_caltech101, load_cub

    kind, _, root = spec.partition("=")
    if not root:
        raise SystemExit(f"--gallery expects KIND=PATH, got {spec!r}")
    if kind == "cub":
        return load_cub(root, split)
    if kind == "caltech101":
        return load_caltech101(root)
    if kind == "folder":
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in exts)
        classes = {name: i for i, name in enumerate(sorted({p.parent.name for p in paths}))}
        return [ImageRecord(i, p, classes[p.parent.name], None, p.parent.name) for i, p in enumerate(paths)]
    raise SystemExit(f"unknown gallery kind {kind!r}")


def _gallery(specs: list[str], split: str):
    """Concatenate galleries; labels are offset so classes from different sources never collide."""
    from dataclasses import replace

    records, offset = [], 0
    for spec in specs:
        part = _records(spec, split)
        records += [replace(r, id=len(records) + i, label=r.label + offset) for i, r in enumerate(part)]
        offset += max((r.label for r in part), default=-1) + 1
    root = os.path.commonpath([str(Path(r.path).resolve().parent) for r in records])
    return records, root


def cmd_export(args: argparse.Namespace) -> None:
    import torch

    from .export import EmbedModel, export_embedder
    from .features.backbone import ResNetTrunk
    from .features.head import EmbeddingHead
    from .features.whitening import Whitening

    whitening = Whitening.load(args.whitening) if args.whitening else None
    head = None
    if args.head:
        state = torch.load(args.head, map_location="cpu", weights_only=True)
        head = EmbeddingHead(state["proj.weight"].shape[1], state["proj.weight"].shape[0], layer_norm=args.layer_norm)
        head.load_state_dict(state)
    scales = tuple(float(v) for v in args.scales.split(","))
    model = EmbedModel(
        ResNetTrunk(args.weights), p=args.p, whitening=whitening, head=head, pooling_type=args.pooling, scales=scales
    )
    meta = {
        "backbone": "resnet50",
        "pooling": f"{args.pooling} p={args.p}" if "gem" in args.pooling else args.pooling,
        "scales": args.scales,
        "whitening": str(args.whitening or ""),
        "head": str(args.head or ""),
    }
    print(f"wrote {export_embedder(model, args.out, size=args.size, metadata=meta)}")


def cmd_build(args: argparse.Namespace) -> None:
    from .build import build_index_dir

    records, root = _gallery(args.gallery, args.split)
    out = build_index_dir(args.embedder, records, root, args.out, kind=args.index, threads=args.threads)
    print(f"index ready in {out} ({len(records)} images)")


def cmd_search(args: argparse.Namespace) -> None:
    from .data.images import load_rgb
    from .engine import SearchEngine, results_to_json

    engine = SearchEngine.load(args.index, detector=args.detector, threads=args.threads, root=args.root)
    image = load_rgb(args.image)
    box = tuple(float(v) for v in args.box.split(",")) if args.box else None
    if box is None and args.auto_box:
        proposals = engine.propose(image)
        box = proposals[0].box
        print(f"query region: {proposals[0].label} ({proposals[0].source}) {tuple(round(v) for v in box)}")
    results, timing = engine.search(image, box, k=args.k, expand=args.expand, verify_top=args.verify)
    if args.json:
        print(json.dumps({"results": results_to_json(results), "timing": timing}, indent=2))
        return
    for r in results:
        flag = f"  exact match, {r.inliers} inliers" if r.exact_match else ""
        print(f"{r.rank + 1:3d}. {r.score:.3f}  {r.class_name:30s} {r.path}{flag}")
    print("  ".join(f"{k} {v:.1f}" for k, v in timing.items()))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .engine import SearchEngine
    from .serve.app import create_app

    engine = SearchEngine.load(args.index, detector=args.detector, threads=args.threads, root=args.root)
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vsearch", description="Visual search engine.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("export", help="export the embedder (ResNet-50 + pooling + whitening/head) to ONNX")
    sp.add_argument("--weights", required=True, help="converted ImageNet ResNet-50 weights (scripts/fetch_weights.py)")
    sp.add_argument("--whitening", help="whitening .npz learned by experiments/descriptors.py")
    sp.add_argument("--head", help="learned head state dict (experiments/learned_head.py); overrides --whitening")
    sp.add_argument("--layer-norm", action="store_true", help="the head was trained with input LayerNorm")
    sp.add_argument("--pooling", choices=["mac", "spoc", "gem", "scda", "scda_gem"], default="gem")
    sp.add_argument("--scales", default="1", help="comma-separated input scales, first must be 1 (e.g. 1,0.7071)")
    sp.add_argument("--p", type=float, default=3.0, help="GeM exponent, also used to combine scales")
    sp.add_argument("--size", type=int, default=256)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("build", help="embed a gallery and build an index directory")
    sp.add_argument("--embedder", required=True)
    sp.add_argument(
        "--gallery",
        action="append",
        required=True,
        metavar="KIND=PATH",
        help="cub=data/CUB_200_2011, caltech101=data/101_ObjectCategories or folder=DIR; repeat to combine",
    )
    sp.add_argument("--split", default="all", help="CUB split (all, test, ...)")
    sp.add_argument("--index", choices=["flat", "hnsw", "ivf_flat", "ivf_pq"], default="ivf_flat")
    sp.add_argument("--out", required=True)
    sp.add_argument("--threads", type=int, help="onnxruntime threads (default: all cores)")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("search", help="query an index from the command line")
    sp.add_argument("--index", required=True)
    sp.add_argument("--image", required=True)
    sp.add_argument("--box", help="query region x1,y1,x2,y2 in pixels")
    sp.add_argument("--auto-box", action="store_true", help="use the best proposal as the query region")
    sp.add_argument("--detector", help="rtdet ONNX model for object proposals")
    sp.add_argument("-k", type=int, default=10)
    sp.add_argument("--verify", type=int, default=0, metavar="N", help="spatially verify the top N")
    sp.add_argument("--expand", action="store_true", help="alpha query expansion")
    sp.add_argument("--threads", type=int)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--root", help="gallery image directory, if not where the index was built")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("serve", help="run the HTTP API and web UI")
    sp.add_argument("--index", required=True)
    sp.add_argument("--detector", help="rtdet ONNX model for object proposals")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--root", help="gallery image directory, if not where the index was built")
    sp.add_argument("--threads", type=int)
    sp.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
