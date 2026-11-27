"""StereoNet (Khamis et al., ECCV 2018) as implemented in the WHU-Stereo repository
(https://github.com/Sheng029/WHU-Stereo, commit 2acd287), ported to PyTorch.

Same layers as `/opt/reference/WHU-Stereo/StereoNet/` (TensorFlow): a shared feature extractor
down to 1/8 resolution, a difference cost volume over disparities [-128, 64) / 8, four 3-D
convolutions, a soft argmin, and three edge-aware refinement stages back to full resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHA = 0.2     # leaky ReLU slope


class ResidualBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.leaky_relu(self.bn1(self.conv1(x)), ALPHA)
        y = self.bn2(self.conv2(y))
        return F.leaky_relu(y + x, ALPHA)


class FeatureExtractor(nn.Module):
    def __init__(self, in_ch: int = 1, ch: int = 32):
        super().__init__()
        layers = []
        for i in range(3):              # three 5x5 convolutions with stride 2: 1/8 resolution
            layers += [nn.Conv2d(in_ch if i == 0 else ch, ch, 5, stride=2, padding=2, bias=False),
                       nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        layers += [ResidualBlock(ch, 1) for _ in range(6)]
        layers += [nn.Conv2d(ch, ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def difference_volume(left: torch.Tensor, right: torch.Tensor, dmin: int, dmax: int) -> torch.Tensor:
    """[N, C, D, H, W]: left(x) - right(x - d) for d in [dmin, dmax), zero where it falls outside."""
    vols = []
    for d in range(dmin, dmax):
        v = torch.zeros_like(left)
        if d < 0:
            v[..., :d] = left[..., :d] - right[..., -d:]
        elif d > 0:
            v[..., d:] = left[..., d:] - right[..., :-d]
        else:
            v = left - right
        vols.append(v)
    return torch.stack(vols, 2)


class CostAggregation(nn.Module):
    def __init__(self, ch: int = 32):
        super().__init__()
        layers = []
        for _ in range(4):
            layers += [nn.Conv3d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm3d(ch), nn.LeakyReLU(ALPHA, inplace=True)]
        layers += [nn.Conv3d(ch, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, cost):
        return self.net(cost).squeeze(1)        # [N, D, H, W]


class Refinement(nn.Module):
    def __init__(self, ch: int = 32, in_ch: int = 1):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(1 + in_ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch),
                                  nn.LeakyReLU(ALPHA, inplace=True))
        self.res = nn.Sequential(*[ResidualBlock(ch, d) for d in (1, 2, 4, 8, 1, 1)])
        self.out = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, disp, image):
        scale = image.shape[-1] / disp.shape[-1]
        disp = F.interpolate(disp, size=image.shape[-2:], mode="bilinear", align_corners=False) * scale
        return self.out(self.res(self.head(torch.cat([disp, image], 1)))) + disp


class StereoNet(nn.Module):
    def __init__(self, min_disp: int = -128, max_disp: int = 64, ch: int = 32):
        super().__init__()
        self.dmin, self.dmax = min_disp // 8, max_disp // 8
        self.features = FeatureExtractor(1, ch)
        self.aggregate = CostAggregation(ch)
        self.refine = nn.ModuleList([Refinement(ch) for _ in range(3)])
        self.register_buffer("candidates", torch.arange(self.dmin, self.dmax, dtype=torch.float32).view(1, -1, 1, 1),
                             persistent=False)

    def forward(self, left, right):
        """left, right: [N, 1, H, W] normalised images. Returns four full-resolution disparity maps, coarse to fine."""
        h, w = left.shape[-2:]
        cost = self.aggregate(difference_volume(self.features(left), self.features(right), self.dmin, self.dmax))
        d0 = (torch.softmax(-cost.float(), 1) * self.candidates).sum(1, keepdim=True)
        outs, d = [d0], d0
        for k, refiner in enumerate(self.refine):           # 1/4, 1/2, full resolution
            f = 2 ** (2 - k)
            img = left if f == 1 else F.interpolate(left, size=(h // f, w // f), mode="bilinear", align_corners=False)
            d = refiner(d, img)
            outs.append(d)
        return [F.interpolate(o, size=(h, w), mode="bilinear", align_corners=False) * (w / o.shape[-1]) for o in outs]
