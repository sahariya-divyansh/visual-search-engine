"""Table 1: which global descriptor, with which whitening, on CUB-200-2011 (zero-shot split).

Protocol (no test-set feedback):
* whitening hyper-parameters (shrinkage, output dimension) are chosen on the validation
  classes (80-99) with whitening learned on the training classes (0-79);
* the chosen setting is re-learned on train+val (0-99) and evaluated once on the test
  classes (100-199), leave-one-out over the 5,924 test images.

Writes results/descriptors.{json,md} and, for every descriptor, its validation-best whitening
(learned on train+val) to artifacts/whitening_<descriptor>_<kind>.npz.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import ARTIFACTS, FEATURES, md_table, save_results

from vsearch.features.extractor import load_features
from vsearch.features.whitening import Whitening, l2n
from vsearch.metrics import evaluate_retrieval

DESCRIPTORS = ["mac", "spoc", "gem", "rmac", "scda", "scda_gem"]
NAMES = {
    "mac": "MAC",
    "spoc": "SPoC",
    "gem": "GeM (p=3)",
    "rmac": "R-MAC",
    "scda": "SCDA",
    "scda_gem": "SCDA mask + GeM",
}
SHRINKAGE = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
DIMS = [64, 128, 256, 512, 1024]


class WhiteningFamily:
    """All (shrinkage, dim) variants of one whitening kind from a single eigendecomposition.

    Same maths as ``Whitening.pca`` / ``Whitening.supervised`` (checked in ``main``), but a
    grid search would otherwise redo a 2048 x 2048 (4096 for SCDA) eigendecomposition per cell.
    """

    def __init__(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        x = x.astype(np.float64)
        self.kind, self.mean = kind, x.mean(axis=0)
        xc = x - self.mean
        self.total = xc.T @ xc / len(x)
        if kind == "pca":
            self.val, self.vec = np.linalg.eigh(self.total)
        else:
            within = np.zeros_like(self.total)
            for c in np.unique(y):
                d = x[y == c] - x[y == c].mean(axis=0)
                within += d.T @ d
            self.wval, self.wvec = np.linalg.eigh(within / len(x))
        self._cache: dict[float, tuple] = {}

    def get(self, shrink: float, dim: int) -> Whitening:
        if self.kind == "pca":
            order = np.argsort(self.val)[::-1][:dim]
            val = np.maximum(self.val[order], 0) + shrink * self.val.mean()
            proj = (self.vec[:, order] / np.sqrt(val)).T
        else:
            if shrink not in self._cache:
                val = np.maximum(self.wval, 0) + shrink * self.wval.mean()
                w = (self.wvec / np.sqrt(val)) @ self.wvec.T
                eigval, eigvec = np.linalg.eigh(w @ self.total @ w.T)
                self._cache[shrink] = (w, eigvec[:, np.argsort(eigval)[::-1]])
            w, eigvec = self._cache[shrink]
            proj = eigvec[:, :dim].T @ w
        return Whitening(self.mean.astype(np.float32), proj.astype(np.float32), self.kind)


def tune(family: WhiteningFamily, val_x, val_y):
    """Grid search on validation; returns (best (shrinkage, dim), best val MAP@R)."""
    best, best_score = None, -1.0
    for shrink, dim in itertools.product(SHRINKAGE, DIMS):
        if dim > val_x.shape[1]:
            continue
        score = evaluate_retrieval(family.get(shrink, dim).apply(val_x), val_y)["MAP@R"]
        if score > best_score:
            best, best_score = (shrink, dim), score
    return best, best_score


def main() -> None:
    feats = load_features(FEATURES / "cub_all.npz")
    labels = feats["labels"]
    train, val, test = labels < 80, (labels >= 80) & (labels < 100), labels >= 100
    trainval = labels < 100
    # the fast path must agree with the library implementation
    probe = feats["gem"][train][:1500]
    for kind, ref in (
        ("pca", Whitening.pca(probe, 64, 0.1)),
        ("supervised", Whitening.supervised(probe, labels[train][:1500], 64, 0.1)),
    ):
        fam = WhiteningFamily(kind, probe, labels[train][:1500]).get(0.1, 64)
        # compare similarities, not vectors: each eigenvector's sign is arbitrary
        a, b = fam.apply(probe[:200]), ref.apply(probe[:200])
        assert np.allclose(a @ a.T, b @ b.T, atol=1e-3), kind

    ARTIFACTS.mkdir(exist_ok=True)
    results, rows = {}, []
    best_overall = (None, -1.0)
    for name in DESCRIPTORS:
        for ms in (False, True):
            key = f"{name}_ms" if ms else name
            if key not in feats:
                continue
            x = feats[key]
            entry = {
                "raw": {
                    "val": evaluate_retrieval(l2n(x[val]), labels[val]),
                    "test": evaluate_retrieval(l2n(x[test]), labels[test]),
                }
            }
            best_kind = (-1.0, None, None)
            for kind in ("pca", "supervised"):
                params, val_score = tune(WhiteningFamily(kind, x[train], labels[train]), x[val], labels[val])
                w = WhiteningFamily(kind, x[trainval], labels[trainval]).get(*params)
                test_metrics = evaluate_retrieval(w.apply(x[test]), labels[test])
                entry[kind] = {"shrinkage": params[0], "dim": params[1], "val_MAP@R": val_score, "test": test_metrics}
                best_kind = max(best_kind, (val_score, kind, w), key=lambda t: t[0])
                if val_score > best_overall[1]:
                    best_overall = ((key, kind, params), val_score)
            # keep the validation-best whitening of every descriptor (learned on train+val)
            best_kind[2].save(ARTIFACTS / f"whitening_{key}_{best_kind[1]}.npz")
            results[key] = entry
            label = NAMES[name] + (" multi-scale" if ms else "")
            rows.append(
                [
                    label,
                    x.shape[1],
                    100 * entry["raw"]["test"]["R@1"],
                    100 * entry["raw"]["test"]["MAP@R"],
                    100 * entry["pca"]["test"]["R@1"],
                    100 * entry["pca"]["test"]["MAP@R"],
                    100 * entry["supervised"]["test"]["R@1"],
                    100 * entry["supervised"]["test"]["MAP@R"],
                ]
            )
            print(rows[-1], flush=True)

    (key, kind, (shrink, dim)), val_score = best_overall
    results["selected"] = {
        "descriptor": key,
        "whitening": kind,
        "shrinkage": shrink,
        "dim": dim,
        "val_MAP@R": val_score,
    }

    header = ["descriptor", "dim", "R@1", "MAP@R", "R@1 PCA-w", "MAP@R PCA-w", "R@1 Lw", "MAP@R Lw"]
    table = md_table(header, rows)
    table += f"\n\nSelected on validation: `{key}` + {kind} whitening (shrinkage {shrink}, {dim}-d)."
    save_results("descriptors", results, table)


if __name__ == "__main__":
    main()
