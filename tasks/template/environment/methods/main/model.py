"""Starter model: EfficientNet-B0 encoder (ImageNet weights from /opt/checkpoints) and an FPN
decoder trained from scratch."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision.ops import FeaturePyramidNetwork

ENCODER_WEIGHTS = "/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
NUM_CLASSES = 3                      # TEMPLATE: the number of classes in task_metric.py

# torchvision efficientnet_b0.features: block index -> output channels (strides 4, 8, 16, 32).
TAPS = OrderedDict([(2, 24), (3, 40), (5, 112), (7, 320)])


class EfficientFPN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, fpn_channels: int = 128, pretrained: bool = True):
        super().__init__()
        net = efficientnet_b0(weights=None)
        if pretrained:
            net.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location="cpu"))
        self.features = net.features[: max(TAPS) + 1]
        self.fpn = FeaturePyramidNetwork(list(TAPS.values()), fpn_channels)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
                          nn.GroupNorm(32, fpn_channels), nn.ReLU(inplace=True))
            for _ in TAPS)
        self.classifier = nn.Conv2d(fpn_channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x 3 x H x W (normalised). Returns B x classes x H x W logits."""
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
        return F.interpolate(self.classifier(fused), size=x.shape[-2:], mode="bilinear", align_corners=False)
