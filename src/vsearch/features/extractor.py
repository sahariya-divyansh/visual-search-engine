"""Descriptor extraction with PyTorch: one backbone pass, every pooling variant.

Used offline (benchmarks, gallery indexing, training data for the learned head).
The serving path uses the exported ONNX embedder instead (see ``export.py``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..data.datasets import ImageRecord
from ..data.images import iter_batches, prepare, random_view
from . import pooling
from .backbone import ResNetTrunk

log = logging.getLogger(__name__)

DESCRIPTORS = ("mac", "spoc", "gem", "rmac", "scda", "scda_gem")


class Extractor:
    def __init__(self, weights: str | Path | None, p: float = 3.0, bf16: bool = True, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.trunk = ResNetTrunk(weights).eval().to(memory_format=torch.channels_last)
        self.p = p
        self.bf16 = bf16

    @torch.inference_mode()
    def feature_map(self, images: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.bf16):
            fmap = self.trunk(images)
        return fmap.float()

    @torch.inference_mode()
    def describe(self, images: np.ndarray, scales: Sequence[float] = (1.0,)) -> dict[str, np.ndarray]:
        """(B, H, W, 3) uint8 RGB -> every descriptor, each (B, D) L2-normalised, plus the SCDA box.

        With several scales (first one = 1.0), ``<name>`` is the single-scale descriptor and
        ``<name>_ms`` the multi-scale one (GeM over scales, as in Radenović et al.)."""
        batch = torch.from_numpy(np.ascontiguousarray(images))
        per_scale: dict[str, list[torch.Tensor]] = {name: [] for name in DESCRIPTORS}
        box = None
        for s in scales:
            x = self.feature_map(pooling.resize_to(batch, s))
            selective, mask = pooling.scda(x, self.p)
            per_scale["mac"].append(pooling.l2n(pooling.mac(x)))
            per_scale["spoc"].append(pooling.l2n(pooling.spoc(x)))
            per_scale["gem"].append(pooling.l2n(pooling.gem(x, self.p)))
            per_scale["rmac"].append(pooling.l2n(pooling.rmac(x)))
            per_scale["scda"].append(selective["scda"])
            per_scale["scda_gem"].append(selective["scda_gem"])
            if s == 1.0:
                box = pooling.mask_box(mask, images.shape[1:3])
        out = {name: v[0].numpy() for name, v in per_scale.items()}  # scales[0] is the base scale
        if len(scales) > 1:
            out.update({f"{n}_ms": pooling.l2n(pooling.power_mean(v, self.p)).numpy() for n, v in per_scale.items()})
        if box is not None:
            out["scda_box"] = box
        return out


def _augmented(image: np.ndarray, i: int, size: int, seed: int, view: int) -> np.ndarray:
    return random_view(image, size, np.random.default_rng((seed, view, i)))


def extract(
    extractor: Extractor,
    records: Sequence[ImageRecord],
    size: int = 256,
    batch_size: int = 32,
    scales: Sequence[float] = (1.0,),
    use_boxes: bool = False,
    views: int = 1,
    seed: int = 0,
    workers: int = 4,
    box_view: str = "letterbox",
) -> dict[str, np.ndarray]:
    """Describe every record. ``views > 1`` adds random augmented views (training data for the head)."""
    paths = [r.path for r in records]
    boxes = [r.box for r in records] if use_boxes else None
    chunks: dict[str, list[np.ndarray]] = {}
    t0 = time.perf_counter()
    for v in range(views):
        if views == 1:
            transform = lambda image, i: prepare(image, size)  # noqa: E731
        else:
            transform = partial(_augmented, size=size, seed=seed, view=v)
        done = 0
        for batch in iter_batches(paths, batch_size, transform, boxes, workers=workers, box_view=box_view):
            for k, arr in extractor.describe(batch, scales).items():
                chunks.setdefault(k, []).append(arr.astype(np.float32))
            done += len(batch)
            if done % (batch_size * 20) == 0 or done == len(paths):
                rate = (v * len(paths) + done) / (time.perf_counter() - t0)
                log.info("view %d/%d: %d/%d images (%.1f img/s)", v + 1, views, done, len(paths), rate)
    out = {k: np.concatenate(v) for k, v in chunks.items()}
    out["labels"] = np.tile(np.array([r.label for r in records]), views)
    out["ids"] = np.tile(np.array([r.id for r in records]), views)
    return out


def save_features(path: str | Path, features: dict[str, np.ndarray], meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: (v.astype(np.float16) if v.dtype == np.float32 and v.ndim == 2 and v.shape[1] > 4 else v)
        for k, v in features.items()
    }
    np.savez(path, **arrays, _meta=np.array(repr(meta or {})))


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {
            k: (data[k].astype(np.float32) if data[k].dtype == np.float16 else data[k])
            for k in data.files
            if k != "_meta"
        }
