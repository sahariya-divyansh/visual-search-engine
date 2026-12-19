"""ResNet-50 trunk (everything up to ``layer4``), ImageNet-pretrained.

The architecture is torchvision's; the weights are timm's ResNet-50 trained with the
RandAugment recipe, whose parameter names match torchvision one-to-one. The model
takes uint8 RGB images in NHWC and normalises them itself.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetTrunk(nn.Module):
    out_channels = 2048
    stride = 32

    def __init__(self, weights: str | Path | None = None) -> None:
        super().__init__()
        net = resnet50()
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            missing, unexpected = net.load_state_dict(state, strict=False)
            if unexpected or set(missing) != {"fc.weight", "fc.bias"}:
                raise ValueError(f"weights do not match ResNet-50: missing={missing} unexpected={unexpected}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)

    def normalize(self, images: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 RGB -> (B, 3, H, W) float, ImageNet-normalised."""
        x = images.permute(0, 3, 1, 2).float()
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.normalize(images))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))
