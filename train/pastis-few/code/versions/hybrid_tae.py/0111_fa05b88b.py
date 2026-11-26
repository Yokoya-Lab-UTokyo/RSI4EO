"""Learned fusion of coarse spatial and full-resolution temporal attention."""
import torch
from torch import nn
from utae import UTAE
from pixeltae import PixelTAE
from seasonal import conv,Block

class HybridTAE(nn.Module):
    def __init__(self,width=48,pixel_width=32,heads=32,**kwargs):
        super().__init__()
        self.core=UTAE(width=width)
        self.detail=PixelTAE(width=pixel_width,heads=heads)
        self.fuse=nn.Sequential(conv(width+pixel_width+128,128,1),Block(128,64),nn.Dropout2d(.15),nn.Conv2d(64,19,1))
        nn.init.zeros_(self.fuse[-1].weight);nn.init.zeros_(self.fuse[-1].bias)
    def forward(self,x,dates):
        a,af=self.core(x,dates,return_features=True)
        b,bf=self.detail(x,dates,return_features=True)
        return .5*(a+b)+self.fuse(torch.cat([af,bf],1))
    def optimizer_groups(self):
        groups=[{'params':[],'scale':1.},{'params':[],'scale':.3}]
        for name,p in self.named_parameters():groups[0 if name.startswith('fuse.') else 1]['params'].append(p)
        return groups
