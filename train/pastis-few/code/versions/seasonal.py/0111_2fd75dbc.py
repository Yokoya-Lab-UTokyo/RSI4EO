"""Compact spatial and pixelwise networks for crop phenology."""
import torch
from torch import nn
from torch.nn import functional as F
from features import N_CHANNELS

def conv(a, b, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False), nn.GroupNorm(8,b), nn.GELU())

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(conv(a,b),conv(b,b))
        self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(self,x): return self.net(x)+self.skip(x)

class SeasonalNet(nn.Module):
    def __init__(self,width=64,dropout=.15,pixel=False,in_channels=N_CHANNELS,**kwargs):
        super().__init__()
        self.pixel=pixel
        self.stem=nn.Sequential(conv(in_channels,128,1),nn.Dropout2d(dropout),conv(128,128,1))
        self.pixel_features=nn.Sequential(conv(128,128,1),nn.Dropout2d(dropout),conv(128,128,1))
        self.pixel_head=nn.Conv2d(128,19,1)
        if not pixel:
            w=width
            self.enc0=Block(128,w)
            self.enc1=nn.Sequential(conv(w,w*2,3,2),Block(w*2,w*2),nn.Dropout2d(dropout))
            self.enc2=nn.Sequential(conv(w*2,w*3,3,2),Block(w*3,w*3),nn.Dropout2d(dropout))
            self.enc3=nn.Sequential(conv(w*3,w*4,3,2),Block(w*4,w*4),nn.Dropout2d(dropout))
            self.dec2=Block(w*7,w*3)
            self.dec1=Block(w*5,w*2)
            self.dec0=Block(w*3,w)
            self.head=nn.Sequential(conv(w+128,w,1),nn.Dropout2d(dropout),nn.Conv2d(w,19,1))
    def forward(self,x,aux=False,return_features=False):
        h=self.stem(x)
        p=self.pixel_features(h)
        pixel=self.pixel_head(p)
        if self.pixel: return (pixel,pixel) if aux else pixel
        a=self.enc0(h);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c)
        up=lambda z,skip:F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        c=self.dec2(torch.cat([c,up(d,c)],1))
        b=self.dec1(torch.cat([b,up(c,b)],1))
        a=self.dec0(torch.cat([a,up(b,a)],1))
        logits=self.head(torch.cat([a,p],1))+.3*pixel
        if return_features:return logits,torch.cat([a,p],1)
        return (logits,pixel) if aux else logits
