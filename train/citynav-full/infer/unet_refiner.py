"""Language-conditioned map refinement with context at several spatial scales."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.condition = nn.Linear(256, cout * 2)

    def forward(self, x, text):
        scale, bias = self.condition(text).chunk(2, dim=-1)
        h = self.norm1(self.conv1(x))
        h = F.gelu(h * (1 + .2 * scale[:, :, None, None]) + bias[:, :, None, None])
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class UNetRefiner(nn.Module):
    def __init__(self, extra_channels=0, **unused):
        super().__init__()
        self.extra_channels = extra_channels
        self.text = nn.Sequential(nn.LayerNorm(4096), nn.Dropout(.3),
                                  nn.Linear(4096, 256), nn.GELU(), nn.Dropout(.2))
        self.vision = nn.Sequential(nn.Conv2d(1024, 96, 1), nn.GroupNorm(8, 96), nn.GELU())
        self.geo = nn.Conv2d(62 + extra_channels, 96, 1)
        self.enc0 = Block(96, 96)
        self.enc1 = Block(96, 160)
        self.enc2 = Block(160, 256)
        self.middle = Block(256, 256)
        self.dec1 = Block(416, 160)
        self.dec0 = Block(256, 96)
        self.out = nn.Conv2d(96, 1, 1)
        self.log_scale = nn.Parameter(torch.tensor(0.))

    def forward(self, base, lms, text, vision, gsam, mask, prior, extra=None):
        text = self.text(text)
        geo = torch.cat((base, lms.flatten(1, 2), gsam * mask, mask, prior[:, None] / 10), 1)
        if self.extra_channels:
            geo = torch.cat((geo, extra * mask), 1)
        x = self.vision(vision * mask) * mask + self.geo(geo.clamp(-8, 8))
        x0 = self.enc0(x, text)
        x1 = self.enc1(F.avg_pool2d(x0, 2), text)
        x2 = self.enc2(F.avg_pool2d(x1, 2), text)
        x2 = self.middle(x2, text)
        x1 = self.dec1(torch.cat((x1, F.interpolate(x2, size=x1.shape[-2:], mode='bilinear', align_corners=False)), 1), text)
        x0 = self.dec0(torch.cat((x0, F.interpolate(x1, size=x0.shape[-2:], mode='bilinear', align_corners=False)), 1), text)
        residual = self.out(x0)[:, 0]
        return prior * self.log_scale.exp().clamp(.5, 2) + residual * mask[:, 0]
