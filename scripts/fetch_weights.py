"""Download the ImageNet-pretrained ResNet-50 trunk and convert it to a safe format.

The timm release file is a legacy (pre-1.6) pickle, which can only be read with
``torch.load(weights_only=False)``, i.e. by unpickling arbitrary objects. So we
first check its SHA-256 against the hash prefix embedded in the file name (the
same convention torch.hub uses), and only then unpickle it once and re-save the
plain tensors, which every later load reads with ``weights_only=True``.

    python scripts/fetch_weights.py --out weights/resnet50_imagenet.pt
"""

from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
import urllib.request
from pathlib import Path

import torch

URL = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/resnet50_ram-a26f946b.pth"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def convert(src: Path, dst: Path) -> None:
    match = re.search(r"-([0-9a-f]{8})\.pth$", src.name)
    if not match:
        raise ValueError(f"{src.name}: no hash prefix in the file name, refusing to unpickle it")
    digest = sha256(src)
    if not digest.startswith(match.group(1)):
        raise ValueError(f"{src.name}: sha256 {digest[:8]} does not match {match.group(1)}")
    state = torch.load(src, map_location="cpu", weights_only=False)  # verified above
    tensors = {k: v.contiguous() for k, v in state.items() if isinstance(v, torch.Tensor)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, dst)
    print(f"{src.name}: sha256 ok, {len(tensors)} tensors -> {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, help="already downloaded .pth (skips the download)")
    p.add_argument("--out", type=Path, default=Path("weights/resnet50_imagenet.pt"))
    args = p.parse_args()
    if args.src:
        convert(args.src, args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / URL.rsplit("/", 1)[1]
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, src)
        convert(src, args.out)


if __name__ == "__main__":
    main()
