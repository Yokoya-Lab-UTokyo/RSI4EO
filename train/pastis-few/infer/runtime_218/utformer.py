"""Temporal self-attention over spatial features before seasonal aggregation."""
import torch
from torch import nn
from torch.nn import functional as F
from utae import UTAE

class UTFormer(UTAE):
    def __init__(self,width=48,depth=2,**kwargs):
        super().__init__(width=width,**kwargs)
        c=width*4
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(c,8,c*3,.1,batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.context_out=nn.Linear(c,c)
        nn.init.zeros_(self.context_out.weight);nn.init.zeros_(self.context_out.bias)
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape
        a=self.enc0(x.flatten(0,1));d1=self.enc1(a);d2=self.enc2(d1);d3=self.enc3(d2)
        _,c,h3,w3=d3.shape
        z=d3.reshape(b,t,c,h3,w3).permute(0,3,4,1,2)
        pos=dates[:,:,None]*self.attention.freq[None,None]
        pos=torch.stack([pos.sin(),pos.cos()],-1).flatten(-2)
        inp=self.attention.norm(z)+self.attention.date_proj(pos)[:,None,None]
        padding=(dates<-1000)[:,None,None].expand(b,h3,w3,t).reshape(b*h3*w3,t)
        delta=self.context_out(self.context(inp.reshape(b*h3*w3,t,c),src_key_padding_mask=padding))
        z=z+delta.reshape(b,h3,w3,t,c)
        d3=z.permute(0,3,4,1,2).reshape(b*t,c,h3,w3)
        attn=self.attention(d3.unflatten(0,(b,t)),dates)
        a,d1,d2,d3=[self.aggregate(v,attn,b,t) for v in [a,d1,d2,d3]]
        z=self.bottleneck(d3)
        up=lambda q,skip:F.interpolate(q,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        z=self.dec2(torch.cat([d2,up(z,d2)],1));z=self.dec1(torch.cat([d1,up(z,d1)],1));z=self.dec0(torch.cat([a,up(z,a)],1))
        logits=self.head(z)
        return (logits,z) if return_features else logits
