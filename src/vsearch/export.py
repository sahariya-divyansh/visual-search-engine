"""Export the query/gallery embedder to ONNX, so serving needs no PyTorch.

The graph takes a (B, S, S, 3) uint8 RGB batch (already resized and cropped, see
``data.images.prepare``) and returns:

* ``embedding`` (B, d): the pooled descriptor (MAC, SPoC, GeM or SCDA, at one or more
  scales), then either the learned head or the whitening, L2-normalised: the vector
  the index stores. Same code as ``features.extractor``, so experiments on cached
  features carry over to the served model;
* ``mask`` (B, h, w): the SCDA object mask at the base scale (largest connected blob
  of above-average activation), from which the engine proposes a query box. The
  connected components are tensor ops (``pooling.largest_component``), so they are in the graph.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import pooling
from .features.backbone import ResNetTrunk
from .features.head import EmbeddingHead
from .features.whitening import Whitening

POOLINGS = ("mac", "spoc", "gem", "scda", "scda_gem")


class EmbedModel(nn.Module):
    def __init__(
        self,
        trunk: ResNetTrunk,
        p: float = 3.0,
        whitening: Whitening | None = None,
        head: EmbeddingHead | None = None,
        pooling_type: str = "gem",
        scales: tuple[float, ...] = (1.0,),
    ):
        super().__init__()
        if pooling_type not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling_type!r}")
        if scales[0] != 1.0:
            raise ValueError("the first scale must be 1.0 (it also gives the SCDA mask)")
        self.trunk, self.p, self.head = trunk, p, head
        self.pooling_type, self.scales = pooling_type, tuple(scales)
        self.whiten = None
        if whitening is not None and head is None:
            self.whiten = nn.Linear(whitening.proj.shape[1], whitening.proj.shape[0])
            with torch.no_grad():
                proj = torch.from_numpy(whitening.proj)
                self.whiten.weight.copy_(proj)
                self.whiten.bias.copy_(-proj @ torch.from_numpy(whitening.mean))

    def _pool(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (L2-normalised descriptor, SCDA mask) for one scale."""
        selective, mask = pooling.scda(x, self.p)
        if self.pooling_type in selective:
            return selective[self.pooling_type], mask
        if self.pooling_type == "mac":
            return pooling.l2n(pooling.mac(x)), mask
        if self.pooling_type == "spoc":
            return pooling.l2n(pooling.spoc(x)), mask
        return pooling.l2n(pooling.gem(x, self.p)), mask

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        descriptors, base_mask = [], None
        for s in self.scales:
            d, mask = self._pool(self.trunk(pooling.resize_to(images, s)))
            descriptors.append(d)
            if base_mask is None:
                base_mask = mask.to(torch.float32)
        g = descriptors[0] if len(descriptors) == 1 else pooling.l2n(pooling.power_mean(descriptors, self.p))
        if self.head is not None:
            g = self.head(g)
        elif self.whiten is not None:
            g = pooling.l2n(self.whiten(g))
        return g, base_mask


def export_embedder(model: EmbedModel, out: str | Path, size: int = 256, metadata: dict[str, str] | None = None):
    import onnx

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    example = torch.zeros(2, size, size, 3, dtype=torch.uint8)
    torch.onnx.export(
        model,
        (example,),
        str(out),
        dynamo=True,
        opset_version=18,
        verbose=False,
        input_names=["images"],
        output_names=["embedding", "mask"],
        dynamic_shapes=({0: torch.export.Dim.DYNAMIC},),
    )
    proto = onnx.load(str(out))
    for value in (*proto.graph.input, *proto.graph.output):
        dim = value.type.tensor_type.shape.dim[0]
        dim.Clear()
        dim.dim_param = "batch"
    del proto.metadata_props[:]
    for key, value in {"input_size": str(size), "input_format": "uint8 NHWC RGB", **(metadata or {})}.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(proto)
    onnx.save(proto, str(out))
    # the exporter may write weights to a sidecar file; they are inline now
    out.with_name(out.name + ".data").unlink(missing_ok=True)

    # parity check against PyTorch
    import onnxruntime as ort

    images = np.random.default_rng(0).integers(0, 256, (2, size, size, 3), dtype=np.uint8)
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": images})[0]
    with torch.inference_mode():
        want = model(torch.from_numpy(images))[0].numpy()
    err = float(np.abs(got - want).max())
    if err > 1e-3:
        raise RuntimeError(f"ONNX embedder disagrees with PyTorch (max abs diff {err:.2e})")
    return out
