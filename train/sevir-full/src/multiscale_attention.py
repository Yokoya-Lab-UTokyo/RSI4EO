"""Optional attention refinements for large-scale storm interactions."""
import torch
from torch import nn
from torch.nn import functional as F

class SpatialTransformer(nn.Module):
    def __init__(self,channels,heads=8,expansion=2,positional=False):
        super().__init__()
        self.norm1=nn.GroupNorm(16,channels)
        self.qkv=nn.Conv2d(channels,channels*3,1)
        self.proj=nn.Conv2d(channels,channels,1)
        self.norm2=nn.GroupNorm(16,channels)
        self.ff=nn.Sequential(nn.Conv2d(channels,channels*expansion,1),nn.GELU(),nn.Conv2d(channels*expansion,channels*expansion,3,padding=1,groups=channels*expansion),nn.GELU(),nn.Conv2d(channels*expansion,channels,1))
        self.heads=heads
        self.pos_gain=nn.Parameter(torch.zeros(channels)) if positional else None
        self.gamma1=nn.Parameter(torch.full((channels,),1e-4))
        self.gamma2=nn.Parameter(torch.full((channels,),1e-4))
    def forward(self,x):
        b,c,h,w=x.shape
        z=self.norm1(x)
        if self.pos_gain is not None:
            yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
            freq=torch.exp(torch.linspace(0,3,c//4,device=x.device))*torch.pi
            pe=torch.cat(((xx[None]*freq[:,None,None]).sin(),(xx[None]*freq[:,None,None]).cos(),(yy[None]*freq[:,None,None]).sin(),(yy[None]*freq[:,None,None]).cos()),0)
            z=z+pe[None].to(z.dtype)*self.pos_gain[None,:,None,None]
        q,k,v=self.qkv(z).reshape(b,3,self.heads,c//self.heads,h*w).unbind(1)
        a=F.scaled_dot_product_attention(q.transpose(-1,-2),k.transpose(-1,-2),v.transpose(-1,-2))
        a=a.transpose(-1,-2).reshape(b,c,h,w)
        x=x+self.proj(a)*self.gamma1[None,:,None,None]
        return x+self.ff(self.norm2(x))*self.gamma2[None,:,None,None]
