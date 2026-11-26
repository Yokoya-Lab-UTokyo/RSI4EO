"""Temporal attention at every pixel, followed by a spatial residual decoder."""
import math
import torch
from torch import nn
from seasonal import SeasonalNet

class PixelTAE(nn.Module):
    def __init__(self,width=32,heads=16,quality_version=1,**kwargs):
        super().__init__();self.heads=heads;self.quality_version=quality_version;v=32
        self.values=nn.Sequential(nn.Conv2d(14,v,1,bias=False),nn.BatchNorm2d(v),nn.GELU(),nn.Conv2d(v,v,1,bias=False),nn.BatchNorm2d(v),nn.GELU())
        self.keys=nn.Conv2d(v,heads,1)
        nn.init.zeros_(self.keys.weight);nn.init.zeros_(self.keys.bias)
        self.centers=nn.Parameter(torch.linspace(19,409,heads))
        self.log_width=nn.Parameter(torch.full((heads,),math.log(22.)))
        self.quality_scale=nn.Parameter(torch.tensor(.7))
        self.spatial=SeasonalNet(width=width,in_channels=v*heads,dropout=.2)
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape
        valid=(dates>=-1000).flatten()
        if valid.all():z=self.values(x.flatten(0,1))
        else:
            values=self.values(x.flatten(0,1)[valid])
            z=values.new_zeros(b*t,32,h,w);z[valid]=values
        key=self.keys(z).view(b,t,self.heads,h,w)
        pos=-.5*((dates[:,:,None]-self.centers[None,None])/self.log_width.exp().clamp(8,60)[None,None])**2
        blue=x[:,:,0]*1943+1166;nir=x[:,:,6]*1785+3206
        whiteness=1.
        if self.quality_version==2:
            red=x[:,:,2]*1959+1429
            whiteness=((blue/(red.clamp_min(0)+200)-.5)/.3).clamp(0,1)*torch.sigmoid((nir-3000)/600)
        quality=-torch.relu(blue-900)/800*whiteness-torch.relu(400-nir)/300-torch.relu(-blue-100)/250
        logits=key+pos[:,:,:,None,None]+quality[:,:,None]*self.quality_scale.clamp(.1,2)
        att=logits.float().softmax(1).to(z.dtype)
        value=z.view(b,t,32,h,w)
        agg=torch.einsum('btkhw,btchw->bkchw',att,value).flatten(1,2)
        return self.spatial(agg,return_features=return_features)
