"""Baseline model: EfficientNet-B0 encoder (ImageNet weights) + FPN decoder, one output: height in metres."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision.ops import FeaturePyramidNetwork

ENCODER_WEIGHTS = "/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
NUM_BANDS = 4

# torchvision efficientnet_b0.features: block index -> output channels (strides 4, 8, 16, 32).
TAPS = OrderedDict([(2, 24), (3, 40), (5, 112), (7, 320)])


class EfficientNetFPN(nn.Module):
    def __init__(self, fpn_channels: int = 128, pretrained: bool = True):
        super().__init__()
        net = efficientnet_b0(weights=None)
        if pretrained:
            net.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location="cpu"))
        # The pretrained stem takes RGB. The near-infrared band gets the mean of the three RGB filters.
        stem = net.features[0][0]
        conv = nn.Conv2d(NUM_BANDS, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=False)
        with torch.no_grad():
            conv.weight[:, :3].copy_(stem.weight)
            conv.weight[:, 3:].copy_(stem.weight.mean(1, keepdim=True))
        net.features[0][0] = conv
        self.features = net.features[: max(TAPS) + 1]
        self.fpn = FeaturePyramidNetwork(list(TAPS.values()), fpn_channels)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
                          nn.GroupNorm(32, fpn_channels), nn.ReLU(inplace=True))
            for _ in TAPS)
        self.regressor = nn.Conv2d(fpn_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x 4 x H x W (normalised). Returns B x H x W heights in metres."""
        feats = OrderedDict()
        h = x
        for i, block in enumerate(self.features):
            h = block(h)
            if i in TAPS:
                feats[str(i)] = h
        pyramid = list(self.fpn(feats).values())
        size = pyramid[0].shape[-2:]
        fused = sum(F.interpolate(head(p), size=size, mode="bilinear", align_corners=False)
                    for head, p in zip(self.heads, pyramid))
        out = F.interpolate(self.regressor(fused), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out[:, 0]
