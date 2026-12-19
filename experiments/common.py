"""Paths and small helpers shared by the experiment scripts.

Every script reads cached features from ``features/`` and writes its numbers to
``results/<name>.json`` plus a Markdown table, so the README tables can be traced back
to a script and a JSON file.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VSEARCH_DATA", ROOT / "data"))
CUB = DATA / "CUB_200_2011"
CALTECH = DATA / "101_ObjectCategories"
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights" / "resnet50_imagenet.pt"
ARTIFACTS = ROOT / "artifacts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def save_results(name: str, payload: dict, table: str | None = None) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2))
    if table:
        (RESULTS / f"{name}.md").write_text(table.rstrip() + "\n")
        print(table)


def md_table(header: list[str], rows: list[list]) -> str:
    def fmt(v):
        return f"{v:.1f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# Descriptors the exported ONNX embedder computes (see ``vsearch.export.EmbedModel``).
# R-MAC is left out: its region grid depends on the aspect ratio, and the served model
# only ever sees square crops, so it would add graph complexity for no measured gain.
SINGLE_SCALE = ("mac", "spoc", "gem", "scda", "scda_gem")
DEPLOYABLE = SINGLE_SCALE + tuple(f"{k}_ms" for k in SINGLE_SCALE)


@dataclass
class FinalEmbedding:
    name: str  # for tables, e.g. "gem + supervised whitening (512-d)"
    key: str  # raw descriptor it is computed from
    kind: str  # "pca" / "supervised" whitening or "proxy_anchor" / "norm_softmax" head
    artifact: Path
    embed: Callable[[np.ndarray], np.ndarray]


def final_embedding() -> FinalEmbedding:
    """The deployable embedding with the best *validation* MAP@R (whitening or learned head).

    Only validation scores are compared, so picking it does not peek at the test classes.
    """
    import torch

    from vsearch.features.head import EmbeddingHead, apply_head
    from vsearch.features.whitening import Whitening

    desc = json.loads((RESULTS / "descriptors.json").read_text())
    options = []
    for key in DEPLOYABLE:
        kind = max(("pca", "supervised"), key=lambda k: desc[key][k]["val_MAP@R"])
        options.append((desc[key][kind]["val_MAP@R"], kind, key))
    head_file = RESULTS / "learned_head.json"
    if head_file.exists():
        heads = json.loads(head_file.read_text())
        options += [(heads[loss]["val_MAP@R"], loss, heads["descriptor"]) for loss in HEADS if loss in heads]
    _, kind, key = max(options)
    if kind in ("pca", "supervised"):
        path = ARTIFACTS / f"whitening_{key}_{kind}.npz"
        w = Whitening.load(path)
        return FinalEmbedding(f"{key} + {kind} whitening ({w.dim}-d)", key, kind, path, w.apply)
    path = ARTIFACTS / f"head_{kind}.pt"
    state = torch.load(path, weights_only=True)
    out_dim, in_dim = state["proj.weight"].shape
    head = EmbeddingHead(in_dim, out_dim, layer_norm=kind == "norm_softmax")
    head.load_state_dict(state)
    return FinalEmbedding(f"{key} + {HEADS[kind]} ({out_dim}-d)", key, kind, path, lambda x: apply_head(head, x))


def train_only_embedding(final: FinalEmbedding, x_train: np.ndarray, y_train: np.ndarray):
    """The final embedding's recipe re-fit on the training classes (0-79) only.

    The deployed whitening is fit on train+val (0-99), so anything tuned *on top of it*
    (re-ranking parameters) must be tuned with this version, or the validation classes
    have been seen.
    """
    from vsearch.features.whitening import Whitening

    if final.kind not in ("pca", "supervised"):
        raise NotImplementedError("re-fitting a learned head on the training classes is not wired up")
    params = json.loads((RESULTS / "descriptors.json").read_text())[final.key][final.kind]
    if final.kind == "pca":
        return Whitening.pca(x_train, dim=params["dim"], shrinkage=params["shrinkage"]).apply
    return Whitening.supervised(x_train, y_train, dim=params["dim"], shrinkage=params["shrinkage"]).apply


HEADS = {"proxy_anchor": "Proxy-Anchor head", "norm_softmax": "NormSoftmax head"}
