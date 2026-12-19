"""Descriptor whitening, learned offline, applied as one affine map.

CNN descriptors have a few dominant, correlated directions (generic "objectness",
colour, background statistics) that swamp the inner product. Whitening rescales the
space so every direction counts equally, which down-weights those co-occurrences
(Jégou & Chum, 2012). Two variants:

* ``pca``: unsupervised PCA-whitening. Small eigenvalues are regularised by adding
  ``shrinkage`` x mean eigenvalue, or noise directions get blown up.
* ``supervised``: the learned whitening of Radenović et al. ("Lw"): whiten by the
  within-class (matching pair) covariance, then rotate by PCA of the result. With
  class labels this is close to LDA. It needs labels, so it is learned on training
  classes only and applied to unseen test classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def _inv_sqrt(cov: np.ndarray, shrinkage: float) -> np.ndarray:
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.maximum(eigval, 0) + shrinkage * eigval.mean()
    return (eigvec / np.sqrt(eigval)) @ eigvec.T


@dataclass
class Whitening:
    mean: np.ndarray  # (D,)
    proj: np.ndarray  # (d, D)
    kind: str = "pca"

    @property
    def dim(self) -> int:
        return self.proj.shape[0]

    def apply(self, x: np.ndarray) -> np.ndarray:
        return l2n((x - self.mean) @ self.proj.T).astype(np.float32)

    @classmethod
    def pca(cls, x: np.ndarray, dim: int | None = None, shrinkage: float = 0.1) -> Whitening:
        x = x.astype(np.float64)
        mean = x.mean(axis=0)
        xc = x - mean
        eigval, eigvec = np.linalg.eigh(xc.T @ xc / len(x))
        order = np.argsort(eigval)[::-1][: dim or x.shape[1]]
        eigval = np.maximum(eigval[order], 0) + shrinkage * eigval.mean()
        proj = (eigvec[:, order] / np.sqrt(eigval)).T
        return cls(mean.astype(np.float32), proj.astype(np.float32), "pca")

    @classmethod
    def supervised(cls, x: np.ndarray, labels: np.ndarray, dim: int | None = None, shrinkage: float = 0.1) -> Whitening:
        x = x.astype(np.float64)
        mean = x.mean(axis=0)
        within = np.zeros((x.shape[1], x.shape[1]))
        for c in np.unique(labels):
            xc = x[labels == c]
            d = xc - xc.mean(axis=0)
            within += d.T @ d
        within /= len(x)
        w = _inv_sqrt(within, shrinkage)
        xw = (x - mean) @ w.T
        eigval, eigvec = np.linalg.eigh(xw.T @ xw / len(x))
        order = np.argsort(eigval)[::-1][: dim or x.shape[1]]
        proj = eigvec[:, order].T @ w
        return cls(mean.astype(np.float32), proj.astype(np.float32), "supervised")

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, proj=self.proj, kind=np.array(self.kind))

    @classmethod
    def load(cls, path: str | Path) -> Whitening:
        with np.load(path) as f:
            return cls(f["mean"], f["proj"], str(f["kind"]))
