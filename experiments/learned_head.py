"""Table 2: a metric-learning head on frozen ResNet-50 descriptors (CUB zero-shot).

For each loss (Proxy-Anchor, normalised softmax):
1. train on the training classes (0-79, 4 augmented views per image) and pick the learning rate
   and the number of epochs by validation MAP@R (classes 80-99, centre views);
2. retrain from scratch on train+val (0-99) with those settings for that many epochs;
3. evaluate once on the test classes (100-199).

The input is the single-scale descriptor that whitened best on validation in Table 1.
Writes results/learned_head.{json,md} and artifacts/head_<loss>.pt.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import ARTIFACTS, FEATURES, RESULTS, SINGLE_SCALE, md_table, save_results

from vsearch.features.extractor import load_features
from vsearch.features.head import HeadConfig, apply_head, train_head
from vsearch.metrics import evaluate_retrieval

LRS = [3e-4, 1e-3, 3e-3]
EPOCHS = 40


def main() -> None:
    # train on the single-scale descriptor (the augmented views have one scale) that whitened best on validation
    desc = json.loads((RESULTS / "descriptors.json").read_text())
    descriptor = max(SINGLE_SCALE, key=lambda k: max(desc[k][w]["val_MAP@R"] for w in ("pca", "supervised")))
    print("descriptor:", descriptor, flush=True)
    aug = load_features(FEATURES / "cub_trainval_aug.npz")
    centre = load_features(FEATURES / "cub_all.npz")
    x_aug, y_aug = aug[descriptor], aug["labels"]
    x, y = centre[descriptor], centre["labels"]
    val, test = (y >= 80) & (y < 100), y >= 100
    train_aug = y_aug < 80

    results, rows = {"descriptor": descriptor}, []
    baseline = evaluate_retrieval(x[test], y[test])
    rows.append(
        [
            f"{descriptor}, no head (reference)",
            x.shape[1],
            100 * baseline["R@1"],
            100 * baseline["R@2"],
            100 * baseline["R@4"],
            100 * baseline["R@8"],
            100 * baseline["MAP@R"],
        ]
    )
    for loss in ("proxy_anchor", "norm_softmax"):
        # 1. model selection on validation
        best = None
        for lr in LRS:
            cfg = HeadConfig(loss=loss, dim=512, epochs=EPOCHS, lr=lr)
            _, cfg = train_head(x_aug[train_aug], y_aug[train_aug], x[val], y[val], cfg)
            top = max(cfg.history, key=lambda h: h["MAP@R"])
            print(loss, lr, "best val", round(top["MAP@R"], 4), "at epoch", top["epoch"], flush=True)
            if best is None or top["MAP@R"] > best[2]:
                best = (lr, top["epoch"] + 1, top["MAP@R"], cfg.history)
        lr, epochs, val_score, history = best
        # 2. retrain on train+val with the selected settings, no early stopping on test
        final_cfg = HeadConfig(loss=loss, dim=512, epochs=epochs, lr=lr)
        head, final_cfg = train_head(x_aug, y_aug, None, None, final_cfg)
        metrics = evaluate_retrieval(apply_head(head, x[test]), y[test])
        ARTIFACTS.mkdir(exist_ok=True)
        torch.save(head.state_dict(), ARTIFACTS / f"head_{loss}.pt")
        results[loss] = {
            "lr": lr,
            "epochs": epochs,
            "val_MAP@R": val_score,
            "val_history": history,
            "test": metrics,
            "config": {k: v for k, v in asdict(final_cfg).items() if k != "history"},
        }
        name = {"proxy_anchor": "Proxy-Anchor head", "norm_softmax": "NormSoftmax head"}[loss]
        rows.append(
            [
                name,
                512,
                100 * metrics["R@1"],
                100 * metrics["R@2"],
                100 * metrics["R@4"],
                100 * metrics["R@8"],
                100 * metrics["MAP@R"],
            ]
        )
        print(rows[-1], flush=True)

    table = md_table(["embedding", "dim", "R@1", "R@2", "R@4", "R@8", "MAP@R"], rows)
    save_results("learned_head", results, table)


if __name__ == "__main__":
    main()
