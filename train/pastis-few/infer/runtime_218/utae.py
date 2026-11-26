"""Multiscale spatial encoder with date-aware temporal attention aggregation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from seasonal import Block,conv

class CosineClassifier(nn.Module):
    def __init__(self,channels):
        super().__init__();self.weight=nn.Parameter(torch.randn(19,channels,1,1)*.05);self.log_scale=nn.Parameter(torch.tensor(math.log(12.)))
    def forward(self,x):
        return F.conv2d(F.normalize(x,dim=1),F.normalize(self.weight,dim=1))*self.log_scale.exp().clamp(3,40)

class TemporalAttention(nn.Module):
    def __init__(self,channels=128,heads=8,keydim=16):
        super().__init__();self.heads=heads;self.keydim=keydim
        self.norm=nn.LayerNorm(channels)
        self.key=nn.Linear(channels,heads*keydim)
        self.query=nn.Parameter(torch.randn(heads,keydim)*.1)
        self.register_buffer('freq',torch.exp(torch.arange(0,channels,2)*(-math.log(1000.)/channels)))
        self.date_proj=nn.Linear(channels,channels)
    def forward(self,x,dates):
        b,t,c,h,w=x.shape
        pos=dates[:,:,None]*self.freq[None,None]
        pos=torch.stack([pos.sin(),pos.cos()],-1).flatten(-2)
        z=x.permute(0,3,4,1,2)
        z=self.norm(z)+self.date_proj(pos)[:,None,None]
        k=self.key(z).reshape(b,h,w,t,self.heads,self.keydim)
        score=(k*self.query).sum(-1)/math.sqrt(self.keydim)
        score=score.masked_fill((dates<-1000)[:,None,None,:,None],-10000.)
        attn=score.float().softmax(3).permute(0,4,3,1,2)
        return attn

class UTAE(nn.Module):
    def __init__(self,width=32,heads=8,n_outputs=19,cosine=False,**kwargs):
        super().__init__();w=width;self.heads=heads
        self.enc0=nn.Sequential(conv(14,w),Block(w,w))
        self.enc1=nn.Sequential(conv(w,w*2,3,2),Block(w*2,w*2))
        self.enc2=nn.Sequential(conv(w*2,w*3,3,2),Block(w*3,w*3))
        self.enc3=nn.Sequential(conv(w*3,w*4,3,2),Block(w*4,w*4))
        self.attention=TemporalAttention(w*4,heads)
        self.bottleneck=nn.Sequential(Block(w*4,w*4),nn.Dropout2d(.15))
        self.dec2=Block(w*7,w*3);self.dec1=Block(w*5,w*2);self.dec0=Block(w*3,w)
        self.head=nn.Sequential(conv(w,w),CosineClassifier(w) if cosine else nn.Conv2d(w,n_outputs,1))
    def aggregate(self,x,attn,b,t):
        bt,c,h,w=x.shape;nh=self.heads
        a=F.interpolate(attn.flatten(0,2)[:,None],size=(h,w),mode='bilinear',align_corners=False)
        a=a.view(b,nh,t,1,h,w)
        x=x.view(b,t,nh,c//nh,h,w).transpose(1,2)
        return (x*a).sum(2).flatten(1,2)
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape
        a=self.enc0(x.flatten(0,1));d1=self.enc1(a);d2=self.enc2(d1);d3=self.enc3(d2)
        attn=self.attention(d3.unflatten(0,(b,t)),dates)
        a,d1,d2,d3=[self.aggregate(z,attn,b,t) for z in [a,d1,d2,d3]]
        z=self.bottleneck(d3)
        up=lambda z,skip:F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        z=self.dec2(torch.cat([d2,up(z,d2)],1));z=self.dec1(torch.cat([d1,up(z,d1)],1));z=self.dec0(torch.cat([a,up(z,a)],1))
        logits=self.head(z)
        return (logits,z) if return_features else logits

def prepare_raw(raw):
    import numpy as np
    mean=np.array([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639],np.float32)
    std=np.array([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299],np.float32)
    x=raw.astype(np.float32).clip(-1000,15000)
    red,green,nir,re,swir=x[:,2],x[:,1],x[:,6],x[:,4],x[:,8]
    vi=np.stack([(nir-red)/(np.maximum(nir+red,200)+200),(nir-swir)/(np.maximum(nir+swir,200)+200),
                 (nir-re)/(np.maximum(nir+re,200)+200),(green-swir)/(np.maximum(green+swir,200)+200)],1).clip(-1,1)
    return np.concatenate([(x-mean[None,:,None,None])/std[None,:,None,None],vi*2],1).astype(np.float16)
