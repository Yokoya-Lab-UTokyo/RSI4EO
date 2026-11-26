"""Query-conditioned localization over a multimodal encoder's image tokens."""
import torch
from torch import nn
from torch.nn import functional as F
from mdn import PointDensity, predict_point
from model import best_pixel, density_loss


class PatchLocalizer(nn.Module):
    def __init__(self, hidden=2560, width=128):
        super().__init__()
        self.density = PointDensity(hidden=hidden)
        self.patch = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.query = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(.15), nn.Linear(hidden, width * 3))
        self.spatial = nn.Conv2d(width + 4, width, 1)
        self.layers = nn.ModuleList([nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in [1, 2, 3]])
        self.norms = nn.ModuleList([nn.GroupNorm(8, width) for _ in range(3)])
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, hidden, input_ids, image_grid, image_token):
        last = hidden[:, -1].float()
        params = self.density(last)
        features = []
        for i in range(len(hidden)):
            patches = hidden[i, input_ids[i] == image_token].float()
            h, w = (image_grid[i, 1:] // 2).tolist()
            patches = self.patch(patches).transpose(0, 1).reshape(1, -1, h, w)
            features.append(F.interpolate(patches, size=(40, 40), mode='bilinear', align_corners=False))
        x = torch.cat(features)
        query = self.query(last).reshape(-1, 3, x.shape[1], 1, 1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 40, device=x.device), torch.linspace(-1, 1, 40, device=x.device), indexing='ij')
        position = torch.stack((xx, yy, xx.square(), yy.square()))[None].expand(len(x), -1, -1, -1)
        x = F.gelu(self.spatial(torch.cat((x, position), 1)))
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = F.gelu(norm(layer(x)) + query[:, i]) + x * .5
        return self.out(x)[:, 0], params


def patch_loss(logits, params, targets, visible):
    from mdn import loss_density
    loss = loss_density(params, targets, visible)
    inside = (targets >= 0).all(1) & (targets <= 1).all(1) & (visible > .5)
    if inside.any():
        loss = loss + density_loss(logits[inside], targets[inside] * 40 - .5, sigma=2.)
    return loss


def patch_point(logits, params, sides):
    points, visible = predict_point(params, sides)
    fine = torch.stack([best_pixel(logits[i:i+1], radius=18 / float(side) * 40)[0] for i, side in enumerate(sides)])
    fine = (fine.float() + .5) / 40
    return torch.where((visible > .5)[:, None], fine, points), visible


def spatial_log_density(logits, params, points):
    """Combine observed-image localization with the continuous outside-view estimate."""
    import math
    from mdn import log_density
    n,h,w=logits.shape
    logp=logits.flatten(1).log_softmax(-1).reshape(n,h,w)+math.log(h*w)
    values=F.grid_sample(logp[:,None],(points*2-1).reshape(n,-1,1,2),mode='bilinear',padding_mode='border',align_corners=False).reshape(n,-1)
    inside=(points>=0).all(-1)&(points<=1).all(-1)
    values=values.masked_fill(~inside,-100)
    return torch.logaddexp(values+F.logsigmoid(params[-1])[:,None],log_density(params,points)+F.logsigmoid(-params[-1])[:,None])
