"""Global descriptors from a convolutional feature map X of shape (B, K, H, W).

All of these turn "what fired, where" into one K-dimensional vector:

* MAC: max over positions (Tolias et al., R-MAC paper).
* SPoC: sum (here: mean, identical after L2) over positions (Babenko & Lempitsky, 2015).
* GeM: generalised mean, (mean x^p)^(1/p); p = 1 is SPoC, p -> inf is MAC
  (Radenović et al., 2018). p = 3 is the value their fine-tuned models settle near.
* R-MAC: MAC over a fixed grid of square regions at 3 scales, each region L2-normalised,
  then summed (Tolias et al., 2016).
* SCDA: keep only positions whose channel-summed activation is above the mean, keep the
  largest connected blob of them, then concatenate avg- and max-pooling over that blob
  (Wei et al., 2017). It is an unsupervised object localiser as much as a descriptor.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def l2n(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + eps)


def mac(x: torch.Tensor) -> torch.Tensor:
    return x.amax(dim=(2, 3))


def spoc(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=(2, 3))


def gem(x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
    return x.clamp(min=eps).pow(p).mean(dim=(2, 3)).pow(1.0 / p)


def rmac_regions(height: int, width: int, levels: int = 3, overlap: float = 0.4) -> list[tuple[int, int, int]]:
    """Square regions (top, left, side) as in Tolias et al.: at level l, side = 2 min(H, W) / (l + 1),
    and the number of regions along the long side is chosen so neighbours overlap by about 40%."""
    short, long_ = min(height, width), max(height, width)
    extra = 0
    if long_ > short:  # how many extra regions the long side gets, from {1..6}
        steps = np.arange(2, 8)
        b = (long_ - short) / (steps - 1)
        extra = int(np.argmin(np.abs((short**2 - short * b) / short**2 - overlap))) + 1
    regions = []
    for level in range(1, levels + 1):
        side = math.floor(2 * short / (level + 1))
        if side < 1:
            continue
        n_w = level + (extra if width > height else 0)
        n_h = level + (extra if height > width else 0)
        tops = np.linspace(0, height - side, n_h).round().astype(int) if n_h > 1 else [(height - side) // 2]
        lefts = np.linspace(0, width - side, n_w).round().astype(int) if n_w > 1 else [(width - side) // 2]
        regions.extend((int(t), int(left), side) for t in tops for left in lefts)
    return regions


def rmac(x: torch.Tensor, levels: int = 3) -> torch.Tensor:
    out = l2n(mac(x))
    for top, left, side in rmac_regions(x.shape[2], x.shape[3], levels):
        out = out + l2n(mac(x[:, :, top : top + side, left : left + side]))
    return out


def _min4(label: torch.Tensor, fill: float) -> torch.Tensor:
    """Minimum over each cell and its 4-neighbours; outside the map counts as ``fill``."""
    p = F.pad(label.unsqueeze(1), (1, 1, 1, 1), value=fill).squeeze(1)
    centre, up, down, left, right = p[:, 1:-1, 1:-1], p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]
    return torch.minimum(torch.minimum(torch.minimum(centre, up), torch.minimum(down, left)), right)


def largest_component(mask: torch.Tensor) -> torch.Tensor:
    """(B, H, W) bool -> the largest 4-connected component of each mask.

    Ties go to the component that starts first in raster order, which is what
    ``scipy.ndimage.label`` followed by ``argmax`` over sizes returns (checked in the tests).
    Written with tensor ops only so that it exports to ONNX: each cell starts with its raster
    index and repeatedly takes the minimum over its neighbours inside the mask, so after
    enough rounds every component is labelled with its first cell. An empty mask becomes all True.
    """
    b, h, w = mask.shape
    n = h * w
    fill = float(n)
    index = torch.arange(n, dtype=torch.float32, device=mask.device).reshape(1, h, w).expand(b, h, w)
    label = torch.where(mask, index, torch.full_like(index, fill))
    exporting = torch.compiler.is_exporting() or torch.onnx.is_in_onnx_export()
    for step in range(n - 1):  # a path inside a component visits at most n cells
        new = torch.where(mask, _min4(label, fill), label)
        if not exporting and step % 4 == 3 and torch.equal(new, label):
            break  # eager mode can stop once nothing changes; an exported graph runs all rounds
        label = new
    flat = label.reshape(b, n)
    size = (flat.unsqueeze(2) == flat.unsqueeze(1)).sum(dim=2).to(torch.float32)
    # largest size first, then smallest label (earliest in raster order); background never wins
    key = torch.where(flat < fill, size * (fill + 1) - flat, torch.full_like(size, -1.0))
    chosen = flat.gather(1, key.argmax(dim=1, keepdim=True)).reshape(b, 1, 1)
    empty = ~mask.flatten(1).any(dim=1).reshape(b, 1, 1)
    return ((label == chosen) & mask) | empty  # logical ops, not where(): ORT has no boolean Where kernel


def scda_mask(x: torch.Tensor) -> torch.Tensor:
    """(B, H, W) bool: largest connected component of {A > mean(A)}, A = sum over channels."""
    a = x.float().sum(dim=1)
    return largest_component(a > a.mean(dim=(1, 2), keepdim=True))


def scda(x: torch.Tensor, p: float = 3.0) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """SCDA descriptors (avg+max concatenation, and masked GeM) and the mask they pooled over."""
    mask = scda_mask(x)
    pooled = masked_pool(x, mask, p)
    return {
        "scda": l2n(torch.cat([l2n(pooled["avg"]), l2n(pooled["max"])], dim=1)),
        "scda_gem": l2n(pooled["gem"]),
    }, mask


def masked_pool(x: torch.Tensor, mask: torch.Tensor, p: float = 3.0) -> dict[str, torch.Tensor]:
    """Average, max and GeM pooling restricted to ``mask``."""
    m = mask.unsqueeze(1).to(x.dtype)
    count = m.sum(dim=(2, 3)).clamp(min=1.0)
    avg = (x * m).sum(dim=(2, 3)) / count
    mx = (x * m - (1 - m) * 1e4).amax(dim=(2, 3))
    g = ((x.clamp(min=1e-6).pow(p) * m).sum(dim=(2, 3)) / count).pow(1.0 / p)
    return {"avg": avg, "max": mx, "gem": g}


def mask_box(mask: torch.Tensor, image_hw: tuple[int, int]) -> np.ndarray:
    """Bounding box (x1, y1, x2, y2) of each mask, in input-image pixels."""
    b, h, w = mask.shape
    sy, sx = image_hw[0] / h, image_hw[1] / w
    boxes = np.zeros((b, 4), np.float32)
    for i, m in enumerate(mask.cpu().numpy()):
        ys, xs = np.nonzero(m)
        boxes[i] = (xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy)
    return boxes


def power_mean(vectors: list[torch.Tensor], p: float = 3.0) -> torch.Tensor:
    """Combine per-scale descriptors (all non-negative) with a generalised mean, as in GeM's multi-scale."""
    return torch.stack([v.clamp(min=1e-6).pow(p) for v in vectors]).mean(dim=0).pow(1.0 / p)


def resize_to(images: torch.Tensor, scale: float) -> torch.Tensor:
    """Resize a (B, H, W, 3) uint8 batch by ``scale`` (antialiased)."""
    if scale == 1.0:
        return images
    x = images.permute(0, 3, 1, 2).float()
    size = (max(32, round(x.shape[2] * scale)), max(32, round(x.shape[3] * scale)))
    x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
