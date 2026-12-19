"""Where is the object? Query regions for "search inside the photo".

Lens-style products search an object *in* the photo, not the whole frame: Pinterest
found that detecting objects (and letting users adjust the crop) was what made visual
search usable, and Bing shows detected objects as hotspots. Two sources of boxes:

* ``OnnxDetector``: any detector exported by my real-time detection project (rtdet).
  Its ONNX graph takes a letterboxed uint8 BGR image and returns decoded boxes,
  scores and classes, so running it needs only onnxruntime.
* SCDA (see ``features/pooling.py``): the bounding box of the most activated blob
  in the backbone's last feature map. Class-agnostic and free, since the embedding
  pass computes it anyway; the fallback when the detector finds nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..ort_session import open_session


@dataclass
class Proposal:
    box: tuple[float, float, float, float]  # x1 y1 x2 y2 in image pixels
    score: float
    label: str
    source: str  # "detector" or "scda"


class OnnxDetector:
    def __init__(self, path: str | Path, threads: int | None = None) -> None:
        self.session = open_session(path, threads)
        inp = self.session.get_inputs()[0]
        self.input_name, self.size = inp.name, int(inp.shape[1])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.class_names = meta.get("class_names", "").split(",") if meta.get("class_names") else []

    def __call__(self, image_rgb: np.ndarray, threshold: float = 0.35, max_boxes: int = 10) -> list[Proposal]:
        h, w = image_rgb.shape[:2]
        k = self.size / max(h, w)
        m = np.array([[k, 0, self.size / 2 - k * w / 2], [0, k, self.size / 2 - k * h / 2]], np.float32)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        net_in = cv2.warpAffine(bgr, m, (self.size, self.size), borderValue=(114, 114, 114))
        boxes, scores, classes = self.session.run(None, {self.input_name: net_in[None]})
        out = []
        for box, score, cls in zip(boxes[0], scores[0], classes[0], strict=True):
            if score < threshold or len(out) >= max_boxes:
                continue
            x1, y1, x2, y2 = (box - np.array([m[0, 2], m[1, 2], m[0, 2], m[1, 2]])) / k
            x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
            y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                name = self.class_names[int(cls)] if int(cls) < len(self.class_names) else str(int(cls))
                out.append(Proposal((x1, y1, x2, y2), float(score), name, "detector"))
        return out
