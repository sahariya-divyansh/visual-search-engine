"""Image loading and preprocessing. NumPy + OpenCV only, shared by training and serving.

Models take uint8 RGB in NHWC layout; normalisation happens inside the model, so the
exported ONNX graph and the PyTorch code see exactly the same input.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def load_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_rgb(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop(image: np.ndarray, box: Sequence[float], pad: float = 0.0) -> np.ndarray:
    """Crop ``box`` (x1, y1, x2, y2), grown by ``pad`` times its size on each side, clipped to the image."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = pad * (x2 - x1), pad * (y2 - y1)
    x1, y1 = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    x2, y2 = min(w, int(np.ceil(x2 + dx))), min(h, int(np.ceil(y2 + dy)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return image
    return image[y1:y2, x1:x2]


def object_box(box: Sequence[float], h: int, w: int) -> tuple[float, float, float, float]:
    """Grow ``box`` around its centre to as square as the image allows.

    The evaluation view centre-crops a square, which would cut the ends off an elongated
    box (a bird in flight, a sofa). The grown box always contains the original one and
    stays inside the image, adding context on the short side instead.
    """
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    bw, bh = min(side, w), min(side, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1 = min(max(cx - bw / 2, 0.0), w - bw)
    ny1 = min(max(cy - bh / 2, 0.0), h - bh)
    return nx1, ny1, nx1 + bw, ny1 + bh


BOX_VIEWS = ("crop", "square", "letterbox")
FILL = (124, 116, 104)  # ImageNet mean colour: zero after normalisation


def box_region(
    image: np.ndarray, box: Sequence[float], mode: str = "letterbox"
) -> tuple[np.ndarray, tuple[float, float]]:
    """The image to embed for a query ``box``, and where its pixel (0, 0) lies in ``image``.

    The evaluation view (``prepare``) centre-crops a square, so the box has to become one:

    * ``crop``: the box as it is; the centre crop cuts the ends off an elongated box;
    * ``square``: the box grown to as square as the image allows (``object_box``), adding
      context on its short side;
    * ``letterbox``: the box padded to a square with a neutral colour and a margin of 1/14
      of its long side, which is exactly what the centre crop removes again. The object is
      kept whole and nothing outside the box is added.
    """
    if mode not in BOX_VIEWS:
        raise ValueError(f"unknown box view {mode!r}, expected one of {BOX_VIEWS}")
    if mode == "square":
        box = object_box(box, *image.shape[:2])
    region = crop(image, box)
    if region is image:  # degenerate box: crop() returned the whole image
        return image, (0.0, 0.0)
    origin = (float(max(0, int(box[0]))), float(max(0, int(box[1]))))
    if mode != "letterbox":
        return region, origin
    h, w = region.shape[:2]
    side = round(max(h, w) * 8 / 7)
    top, left = (side - h) // 2, (side - w) // 2
    padded = np.empty((side, side, 3), region.dtype)
    padded[:] = FILL
    padded[top : top + h, left : left + w] = region
    return padded, (origin[0] - left, origin[1] - top)


def resize_short(image: np.ndarray, short: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = short / min(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interp)


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    top, left = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return image[top : top + size, left : left + size]


def prepare(image: np.ndarray, size: int = 256) -> np.ndarray:
    """Evaluation view: resize the short side to size * 8/7, then centre-crop ``size``."""
    return center_crop(resize_short(image, round(size * 8 / 7)), size)


def random_view(image: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Training view: random resized crop (scale 0.35-1, aspect 3/4-4/3) and horizontal flip."""
    h, w = image.shape[:2]
    for _ in range(10):
        area = h * w * rng.uniform(0.35, 1.0)
        ratio = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        cw, ch = round(np.sqrt(area * ratio)), round(np.sqrt(area / ratio))
        if 0 < cw <= w and 0 < ch <= h:
            x, y = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
            image = image[y : y + ch, x : x + cw]
            break
    view = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return view[:, ::-1].copy() if rng.random() < 0.5 else view


def iter_batches(
    paths: Sequence[str | Path],
    batch_size: int,
    transform: Callable[[np.ndarray, int], np.ndarray],
    boxes: Sequence[Sequence[float] | None] | None = None,
    workers: int = 4,
    box_view: str = "letterbox",
) -> Iterator[np.ndarray]:
    """Decode and transform images on a thread pool (OpenCV releases the GIL), in order.

    ``transform(image, i)`` gets the item index, so random augmentation can be seeded per
    item and stay reproducible however the threads interleave. ``boxes`` are turned into
    images with ``box_region(image, box, box_view)``.
    """

    def load(i: int) -> np.ndarray:
        image = load_rgb(paths[i])
        if boxes is not None and boxes[i] is not None:
            image = box_region(image, boxes[i], box_view)[0]
        return transform(image, i)

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(paths), batch_size):
            idx = range(start, min(start + batch_size, len(paths)))
            yield np.stack(list(pool.map(load, idx)))
