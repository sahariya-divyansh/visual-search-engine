"""Datasets used for evaluation and as demo galleries.

CUB-200-2011 (11,788 bird photos, 200 species, one box per image) is the standard
zero-shot retrieval benchmark: train on the first 100 species, test on the other
100, so every test query is a species the model never saw labelled. Following the
advice of *A Metric Learning Reality Check*, the training classes are further split
(80 train / 20 validation) and every choice is made on validation; the test split is
used once, for the reported numbers.

Caltech-101 (8,709 images once the duplicated ``Faces_easy`` folder is dropped) is
the gallery for the instance-level ("is this the same picture/object?") benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CUB_SPLITS = {
    "train": range(0, 80),
    "val": range(80, 100),
    "trainval": range(0, 100),
    "test": range(100, 200),
    "all": range(0, 200),
}


@dataclass(frozen=True)
class ImageRecord:
    id: int
    path: Path
    label: int
    box: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 in pixels
    class_name: str = ""


def _read_table(path: Path) -> dict[int, list[str]]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            key, *rest = line.split()
            rows[int(key)] = rest
    return rows


def load_cub(root: str | Path, split: str = "all") -> list[ImageRecord]:
    root = Path(root)
    if split not in CUB_SPLITS:
        raise ValueError(f"unknown CUB split {split!r}, expected one of {sorted(CUB_SPLITS)}")
    images = _read_table(root / "images.txt")
    labels = _read_table(root / "image_class_labels.txt")
    boxes = _read_table(root / "bounding_boxes.txt")
    classes = _read_table(root / "classes.txt")
    keep = set(CUB_SPLITS[split])
    records = []
    for image_id, (rel,) in sorted(images.items()):
        label = int(labels[image_id][0]) - 1
        if label not in keep:
            continue
        x, y, w, h = map(float, boxes[image_id])
        name = classes[label + 1][0].split(".", 1)[1].replace("_", " ")
        records.append(ImageRecord(image_id, root / "images" / rel, label, (x, y, x + w, y + h), name))
    return records


def load_caltech101(root: str | Path, exclude: tuple[str, ...] = ("Faces_easy",)) -> list[ImageRecord]:
    """``exclude`` drops ``Faces_easy``, which holds tighter crops of the ``Faces`` photos."""
    root = Path(root)
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name not in exclude)
    records = []
    for label, folder in enumerate(folders):
        for path in sorted(folder.glob("*.jpg")):
            records.append(ImageRecord(len(records), path, label, None, folder.name))
    return records
