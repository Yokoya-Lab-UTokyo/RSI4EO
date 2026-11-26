"""Residual fusion of a temporal transformer and pixel spectral attention."""
import torch
from torch import nn
from utformer import UTFormer
from pixeltae import PixelTAE
from seasonal import conv,Block


class HybridFormer(nn.Module):
    def __init__(self,width=96,pixel_width=32,heads=32,quality_version=2,core_config=None,**kwargs):
        super().__init__()
        if core_config:
            from networks import build_model
            self.core=build_model(core_config)
        else:self.core=UTFormer(width=width)
        self.detail=PixelTAE(width=pixel_width,heads=heads,quality_version=quality_version)
        self.fuse=nn.Sequential(conv(width+pixel_width+128+19,128,1),Block(128,64),nn.Dropout2d(.15),nn.Conv2d(64,19,1))
        nn.init.zeros_(self.fuse[-1].weight);nn.init.zeros_(self.fuse[-1].bias)
    def forward(self,x,dates):
        a,af=self.core(x,dates,return_features=True)
        b,bf=self.detail(x,dates,return_features=True)
        return a+self.fuse(torch.cat([af,bf,b],1))
    def optimizer_groups(self):
        return [dict(params=[p for n,p in self.named_parameters() if n.startswith('fuse.')],scale=1.),
                dict(params=[p for n,p in self.named_parameters() if not n.startswith('fuse.')],scale=.2)]
