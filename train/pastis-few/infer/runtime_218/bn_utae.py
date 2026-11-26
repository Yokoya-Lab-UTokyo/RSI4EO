"""Learned interpolation between image-wise and population feature normalization."""
import torch
from torch import nn
from torch.nn import functional as F
from utae import UTAE

class MixedNorm(nn.Module):
    def __init__(self,gn):
        super().__init__();self.gn=gn;self.bn=nn.BatchNorm2d(gn.num_channels,momentum=.03)
        self.gate=nn.Parameter(torch.tensor(.05))
    def forward(self,x):
        if getattr(self,'population_only',False):return self.bn(x)
        rate=self.gate.clamp(0.,1.)
        return self.gn(x)*(1-rate)+self.bn(x)*rate

def replace_norm(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.GroupNorm):setattr(module,name,MixedNorm(child))
        else:replace_norm(child)

class BNUTAE(UTAE):
    def __init__(self,width=48,population_norm=False,**kwargs):
        super().__init__(width=width,**kwargs);replace_norm(self)
        if population_norm:
            for m in self.modules():
                if isinstance(m,MixedNorm):
                    m.population_only=True;m.gate.data.fill_(1.);m.gate.requires_grad_(False)
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape;valid=(dates>=-1000).flatten()
        z=x.flatten(0,1)[valid]
        a=self.enc0(z);d1=self.enc1(a);d2=self.enc2(d1);d3=self.enc3(d2)
        def dense(z):
            out=z.new_zeros(b*t,*z.shape[1:]);out[valid]=z;return out
        a,d1,d2,d3=[dense(z) for z in [a,d1,d2,d3]]
        attn=self.attention(d3.unflatten(0,(b,t)),dates)
        a,d1,d2,d3=[self.aggregate(z,attn,b,t) for z in [a,d1,d2,d3]]
        z=self.bottleneck(d3)
        up=lambda z,skip:F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        z=self.dec2(torch.cat([d2,up(z,d2)],1));z=self.dec1(torch.cat([d1,up(z,d1)],1));z=self.dec0(torch.cat([a,up(z,a)],1))
        logits=self.head(z)
        return (logits,z) if return_features else logits
    def optimizer_groups(self):
        groups=[{'params':[],'scale':.3},{'params':[],'scale':1.},{'params':[],'scale':5.}]
        for name,p in self.named_parameters():
            if p.requires_grad:groups[2 if name.endswith('.gate') else 1 if '.bn.' in name else 0]['params'].append(p)
        return groups
