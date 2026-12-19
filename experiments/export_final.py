"""Export the embedding chosen on the validation classes (see ``common.final_embedding``) to ONNX.

python experiments/export_final.py --out artifacts/embedder.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import WEIGHTS, final_embedding

from vsearch.cli import main as cli


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="artifacts/embedder.onnx")
    args = p.parse_args()
    final = final_embedding()
    print(f"exporting {final.name}")
    multi = final.key.endswith("_ms")
    pooling = final.key.removesuffix("_ms")
    scales = f"1,{2**-0.5}" if multi else "1"  # the scales experiments/extract_features.py used
    argv = ["export", "--weights", str(WEIGHTS), "--out", args.out, "--pooling", pooling, "--scales", scales]
    if final.kind in ("pca", "supervised"):
        argv += ["--whitening", str(final.artifact)]
    else:
        argv += ["--head", str(final.artifact)] + (["--layer-norm"] if final.kind == "norm_softmax" else [])
    cli(argv)


if __name__ == "__main__":
    main()
