"""Synthetic "phone photo" queries for instance-level retrieval.

There is no public benchmark of phone photos of Caltech-101 images, so queries are
made by degrading gallery images the way a camera would: a partial, rotated,
perspective-distorted view, lighting and white-balance shifts, blur, sensor noise and
JPEG compression. The hard variant also places the picture inside another image,
as when someone photographs a poster, a screen or a product on a shelf, so the
target fills only part of the frame. The ground truth is the source image. This is a
controlled stress test, not a substitute for real photos, and it is reported as such.
"""

from __future__ import annotations

import cv2
import numpy as np


def _perspective(image: np.ndarray, rng: np.random.Generator, jitter: float) -> np.ndarray:
    h, w = image.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32) * np.float32([w, h])
    angle = rng.uniform(-15, 15)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    dst = np.hstack([dst, np.ones((4, 1), np.float32)]) @ rot.T
    dst -= dst.min(axis=0)
    size = (int(np.ceil(dst[:, 0].max())), int(np.ceil(dst[:, 1].max())))
    m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    return cv2.warpPerspective(image, m, size, borderMode=cv2.BORDER_REPLICATE)


def _photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = image.astype(np.float32) / 255.0
    img = img ** rng.uniform(0.7, 1.4)  # exposure / gamma
    img = img * rng.uniform(0.8, 1.2, 3)[None, None, :]  # white balance
    img = (img - 0.5) * rng.uniform(0.75, 1.2) + 0.5 + rng.uniform(-0.08, 0.08)  # contrast, brightness
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0.0, 1.6)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    noise = rng.normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _jpeg(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if ok else image


def phone_photo(
    image: np.ndarray, rng: np.random.Generator, background: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Returns (query image, box of the target inside it).

    ``background`` given: the "in-scene" variant, where the target covers 25-60% of the frame.
    """
    h, w = image.shape[:2]
    keep = np.sqrt(rng.uniform(0.55, 0.9))  # partial view: 55-90% of the area
    ch, cw = int(h * keep), int(w * keep)
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    view = _perspective(image[y : y + ch, x : x + cw], rng, jitter=0.12)

    if background is None:
        out, box = view, (0.0, 0.0, float(view.shape[1]), float(view.shape[0]))
    else:
        bh, bw = background.shape[:2]
        frac = np.sqrt(rng.uniform(0.25, 0.6))
        scale = frac * min(bw / view.shape[1], bh / view.shape[0])
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        vh, vw = view.shape[:2]
        oy, ox = int(rng.integers(0, bh - vh + 1)), int(rng.integers(0, bw - vw + 1))
        out = background.copy()
        out[oy : oy + vh, ox : ox + vw] = view
        box = (float(ox), float(oy), float(ox + vw), float(oy + vh))

    target_short = int(rng.integers(280, 480))
    s = target_short / min(out.shape[:2])
    out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    box = tuple(v * s for v in box)
    return _jpeg(_photometric(out, rng), rng), box
