"""Starter model: two EfficientNet-B0 encoders (ImageNet weights), one for the pre-event optical
image and one for the post-event SAR image; their features are concatenated at each scale and
decoded by an FPN into 4 classes (background, intact, damaged, destroyed)."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision.ops import FeaturePyramidNetwork

ENCODER_WEIGHTS = "/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
NUM_CLASSES = 4

# torchvision efficientnet_b0.features: block index -> output channels (strides 4, 8, 16, 32).
TAPS = OrderedDict([(2, 24), (3, 40), (5, 112), (7, 320)])


def _encoder(pretrained: bool) -> nn.Sequential:
    net = efficientnet_b0(weights=None)
    if pretrained:
        net.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location="cpu"))
    return net.features[: max(TAPS) + 1]


def _taps(features: nn.Sequential, x: torch.Tensor) -> list[torch.Tensor]:
    out = []
    for i, block in enumerate(features):
        x = block(x)
        if i in TAPS:
            out.append(x)
    return out


class DualEfficientNetFPN(nn.Module):
    """Input: 6 x H x W, the optical image's 3 channels then the SAR band repeated 3 times."""

    def __init__(self, num_classes: int = NUM_CLASSES, fpn_channels: int = 128,
                 pretrained: bool = True):
        super().__init__()
        self.optical = _encoder(pretrained)
        self.sar = _encoder(pretrained)
        self.fpn = FeaturePyramidNetwork([2 * c for c in TAPS.values()], fpn_channels)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
                          nn.GroupNorm(32, fpn_channels), nn.ReLU(inplace=True))
            for _ in TAPS)
        self.classifier = nn.Conv2d(fpn_channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fo, fs = _taps(self.optical, x[:, :3]), _taps(self.sar, x[:, 3:])
        feats = OrderedDict((str(i), torch.cat([a, b], 1)) for i, a, b in zip(TAPS, fo, fs))
        pyramid = list(self.fpn(feats).values())
        size = pyramid[0].shape[-2:]
        fused = sum(F.interpolate(head(p), size=size, mode="bilinear", align_corners=False)
                    for head, p in zip(self.heads, pyramid))
        return F.interpolate(self.classifier(fused), size=x.shape[-2:], mode="bilinear",
                             align_corners=False)
