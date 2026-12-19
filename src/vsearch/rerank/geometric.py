"""Spatial verification with local features: is the candidate the *same* object?

Global descriptors find "looks similar". For "is this exactly the same product /
landmark / page" retrieval systems re-rank the top results by matching local
features and counting the matches that agree on one geometric transform (DELF,
DELG and most instance-retrieval pipelines do this). Here:

* keypoints and descriptors: OpenCV SIFT, converted to RootSIFT (Arandjelović &
  Zisserman, 2012: L1-normalise, square root), which makes the L2 distance a
  Hellinger kernel and matches noticeably better;
* matching: mutual nearest neighbours that also pass Lowe's ratio test;
* RANSAC, written out here: minimal samples (3 points for affine, 4 for a
  homography solved by normalised DLT), inlier threshold in pixels, then a
  least-squares refit on the inliers. Hypotheses are fitted and scored in batches with
  NumPy. When there are few matches (the usual case for a wrong candidate), every
  minimal sample is tried, which is both exact and cheaper than random sampling;
  otherwise random samples are drawn until the requested confidence is reached.
The verification score is the inlier count.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import cv2
import numpy as np


@dataclass
class LocalFeatures:
    points: np.ndarray  # (N, 2) float32 pixel coordinates (in the resized image)
    descriptors: np.ndarray  # (N, 128) float32 RootSIFT, unit L2 norm

    def __len__(self) -> int:
        return len(self.points)


def extract_local(image_rgb: np.ndarray, max_features: int = 1000, max_side: int = 640) -> LocalFeatures:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    scale = max_side / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(keypoints) == 0:
        return LocalFeatures(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
    desc = desc / (np.abs(desc).sum(axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc).astype(np.float32)  # RootSIFT
    return LocalFeatures(np.array([k.pt for k in keypoints], np.float32), desc)


def match(a: LocalFeatures, b: LocalFeatures, ratio: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    """Indices (ia, ib) of mutual nearest neighbours passing the ratio test."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    d2 = np.maximum(2.0 - 2.0 * (a.descriptors @ b.descriptors.T), 0)
    nn_ab = np.argpartition(d2, 1, axis=1)[:, :2]
    first = np.where(d2[np.arange(len(a)), nn_ab[:, 0]] <= d2[np.arange(len(a)), nn_ab[:, 1]], nn_ab[:, 0], nn_ab[:, 1])
    second = np.where(first == nn_ab[:, 0], nn_ab[:, 1], nn_ab[:, 0])
    rows = np.arange(len(a))
    ok_ratio = np.sqrt(d2[rows, first]) < ratio * np.sqrt(d2[rows, second])
    mutual = d2.argmin(axis=0)[first] == rows
    keep = ok_ratio & mutual
    return rows[keep], first[keep]


# -- geometric models ---------------------------------------------------------------------------


def _normalize(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centroid at the origin, mean distance sqrt(2)."""
    c = p.mean(axis=0)
    s = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-9)
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (p - c) * s, t


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Normalised DLT for >= 4 correspondences."""
    s, ts = _normalize(src.astype(np.float64))
    d, td = _normalize(dst.astype(np.float64))
    n = len(s)
    a = np.zeros((2 * n, 9))
    a[0::2, 0:2], a[0::2, 2] = s, 1
    a[0::2, 6:8], a[0::2, 8] = -d[:, :1] * s, -d[:, 0]
    a[1::2, 3:5], a[1::2, 5] = s, 1
    a[1::2, 6:8], a[1::2, 8] = -d[:, 1:] * s, -d[:, 1]
    _, sv, vt = np.linalg.svd(a)
    if sv[7] < 1e-9 * sv[0]:  # rank < 8: degenerate (e.g. collinear) correspondences
        return None
    h = np.linalg.inv(td) @ vt[-1].reshape(3, 3) @ ts
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else None


def fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares affine map for >= 3 correspondences, as a 3x3 matrix."""
    a = np.hstack([src.astype(np.float64), np.ones((len(src), 1))])
    sol, _, rank_, _ = np.linalg.lstsq(a, dst.astype(np.float64), rcond=None)
    if rank_ < 3:
        return None
    return np.vstack([sol.T, [0, 0, 1]])


def project(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    ph = np.hstack([p, np.ones((len(p), 1))]) @ h.T
    return ph[:, :2] / np.where(np.abs(ph[:, 2:]) < 1e-12, 1e-12, ph[:, 2:])


def _plausible(h: np.ndarray) -> bool:
    """Reject flips and extreme scale changes (not a view of the same object)."""
    det = np.linalg.det(h[:2, :2])
    return 1 / 25 < det < 25


def _fit_minimal_affine(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Affine maps from batches of 3 correspondences: (B, 3, 2) x 2 -> (B, 3, 3), valid mask."""
    a = np.concatenate([src, np.ones((*src.shape[:2], 1))], axis=2)
    ok = np.abs(np.linalg.det(a)) > 1e-6  # collinear samples
    h = np.zeros((len(src), 3, 3))
    h[:, 2, 2] = 1
    h[ok, :2, :] = np.linalg.solve(a[ok], dst[ok]).transpose(0, 2, 1)
    return h, ok


def _normalize_batch(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = p.mean(axis=1, keepdims=True)
    s = np.sqrt(2) / np.maximum(np.linalg.norm(p - c, axis=2).mean(axis=1), 1e-9)
    t = np.zeros((len(p), 3, 3))
    t[:, 0, 0] = t[:, 1, 1] = s
    t[:, :2, 2] = -s[:, None] * c[:, 0]
    t[:, 2, 2] = 1
    return (p - c) * s[:, None, None], t


def _fit_minimal_homography(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised DLT on batches of 4 correspondences: (B, 4, 2) x 2 -> (B, 3, 3), valid mask."""
    s, ts = _normalize_batch(src)
    d, td = _normalize_batch(dst)
    a = np.zeros((len(src), 8, 9))
    a[:, 0::2, 0:2], a[:, 0::2, 2] = s, 1
    a[:, 0::2, 6:8], a[:, 0::2, 8] = -d[:, :, :1] * s, -d[:, :, 0]
    a[:, 1::2, 3:5], a[:, 1::2, 5] = s, 1
    a[:, 1::2, 6:8], a[:, 1::2, 8] = -d[:, :, 1:] * s, -d[:, :, 1]
    _, sv, vt = np.linalg.svd(a)
    h = np.linalg.inv(td) @ vt[:, -1].reshape(-1, 3, 3) @ ts
    ok = (sv[:, 7] >= 1e-9 * sv[:, 0]) & (np.abs(h[:, 2, 2]) > 1e-12)
    h[ok] /= h[ok, 2, 2][:, None, None]
    return h, ok


def _sample_sets(n: int, k: int, max_iters: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Minimal sample index sets: all of them if there are at most ``max_iters``, else random ones."""
    if comb(n, k) <= max_iters:
        return np.array(list(combinations(range(n), k))), True
    draws = rng.integers(0, n, (2 * max_iters, k))
    distinct = np.ones(len(draws), bool)
    for i in range(k):
        for j in range(i + 1, k):
            distinct &= draws[:, i] != draws[:, j]
    return draws[distinct][:max_iters], False


def ransac(
    src: np.ndarray,
    dst: np.ndarray,
    model: str = "affine",
    threshold: float = 8.0,
    confidence: float = 0.999,
    max_iters: int = 2000,
    seed: int = 0,
    batch: int = 256,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Robustly fit ``model`` ("affine" or "homography"). Returns (matrix or None, inlier mask)."""
    fit_one, fit_many, k = (
        (fit_affine, _fit_minimal_affine, 3) if model == "affine" else (fit_homography, _fit_minimal_homography, 4)
    )
    src, dst = src.astype(np.float64), dst.astype(np.float64)
    n = len(src)
    best_h, best = None, np.zeros(n, bool)
    if n < k:
        return None, best
    samples, exhaustive = _sample_sets(n, k, max_iters, np.random.default_rng(seed))
    src_h = np.hstack([src, np.ones((n, 1))])
    needed = len(samples)
    for start in range(0, len(samples), batch):
        if start >= needed:
            break
        idx = samples[start : start + batch]
        h, ok = fit_many(src[idx], dst[idx])
        det = np.linalg.det(h[:, :2, :2])
        ok &= (det > 1 / 25) & (det < 25)  # same plausibility test as _plausible
        if not ok.any():
            continue
        h = h[ok]
        proj = np.einsum("bij,nj->bni", h, src_h)
        z = np.where(np.abs(proj[..., 2:]) < 1e-12, 1e-12, proj[..., 2:])
        inliers = np.linalg.norm(proj[..., :2] / z - dst, axis=2) < threshold
        j = int(inliers.sum(axis=1).argmax())
        if inliers[j].sum() > best.sum():
            best_h, best = h[j], inliers[j]
            w = best.mean()
            if not exhaustive:  # samples so that P(at least one all-inlier sample) >= confidence
                needed = int(np.ceil(np.log(1 - confidence) / np.log(max(1 - w**k, 1e-12)))) if w < 1 else 0
    if best_h is not None and best.sum() > k:  # refit on all inliers
        h = fit_one(src[best], dst[best])
        if h is not None and _plausible(h):
            refined = np.linalg.norm(project(h, src) - dst, axis=1) < threshold
            if refined.sum() >= best.sum():
                best_h, best = h, refined
    return best_h, best


def verify(a: LocalFeatures, b: LocalFeatures, model: str = "affine", threshold: float = 8.0) -> int:
    """Number of RANSAC inliers between two images (0 if they cannot be related)."""
    ia, ib = match(a, b)
    if len(ia) < (3 if model == "affine" else 4):
        return 0
    h, inliers = ransac(a.points[ia], b.points[ib], model, threshold)
    return int(inliers.sum()) if h is not None else 0
