"""Starter model: torchvision Mask R-CNN on an EfficientNet-B0 + FPN backbone, one class (ship).

Only the EfficientNet-B0 encoder starts from pretrained (ImageNet) weights; the FPN, the
region proposal network and the box and mask heads are built here and trained from scratch.
"""

import torch
from torchvision.models import efficientnet_b0
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops import FrozenBatchNorm2d
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

ENCODER_WEIGHTS = "/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
NUM_CLASSES = 2             # background + ship

# torchvision efficientnet_b0.features: block index -> output channels (strides 4, 8, 16, 32).
TAPS = {"2": 24, "3": 40, "5": 112, "7": 320}


def build_model(pretrained: bool = True) -> MaskRCNN:
    # BatchNorm statistics stay those of ImageNet: detection batches are too small to estimate them.
    net = efficientnet_b0(weights=None, norm_layer=FrozenBatchNorm2d)
    if pretrained:
        net.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location="cpu"))
    backbone = BackboneWithFPN(net.features, return_layers={k: str(i) for i, k in enumerate(TAPS)},
                               in_channels_list=list(TAPS.values()), out_channels=256,
                               extra_blocks=LastLevelMaxPool())
    # Most HRSID ships are under 32 x 32 pixels, so the anchors start at 16 (one size per level).
    anchors = AnchorGenerator(sizes=((16,), (32,), (64,), (128,), (256,)), aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    return MaskRCNN(backbone, num_classes=NUM_CLASSES, rpn_anchor_generator=anchors,
                    min_size=800, max_size=800, box_detections_per_img=100)
