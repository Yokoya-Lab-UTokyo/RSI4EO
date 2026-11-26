"""Temporal context at both quarter and eighth spatial resolution."""
import torch
from torch import nn
from torch.nn import functional as F
from utformer import UTFormer


class UTFormerFine(UTFormer):
    def __init__(self,width=96,depth=2,**kwargs):
        super().__init__(width=width,depth=depth,**kwargs)
        c=width*3
        self.fine_norm=nn.LayerNorm(c)
        self.fine_date=nn.Linear(width*4,c)
        self.fine_context=nn.TransformerEncoder(nn.TransformerEncoderLayer(c,8,c*3,.1,batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.fine_out=nn.Linear(c,c)
        nn.init.zeros_(self.fine_out.weight);nn.init.zeros_(self.fine_out.bias)
    def temporal_context(self,z,b,t,dates,pos,fine=False):
        _,c,h,w=z.shape
        value=z.reshape(b,t,c,h,w).permute(0,3,4,1,2)
        norm=self.fine_norm if fine else self.attention.norm
        date=self.fine_date if fine else self.attention.date_proj
        context=self.fine_context if fine else self.context
        output=self.fine_out if fine else self.context_out
        inp=norm(value)+date(pos)[:,None,None]
        padding=(dates<-1000)[:,None,None].expand(b,h,w,t).reshape(b*h*w,t)
        delta=output(context(inp.reshape(b*h*w,t,c),src_key_padding_mask=padding))
        value=value+delta.reshape(b,h,w,t,c)
        return value.permute(0,3,4,1,2).reshape(b*t,c,h,w)
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape
        pos=dates[:,:,None]*self.attention.freq[None,None]
        pos=torch.stack([pos.sin(),pos.cos()],-1).flatten(-2)
        a=self.enc0(x.flatten(0,1));d1=self.enc1(a);d2=self.enc2(d1)
        d2=self.temporal_context(d2,b,t,dates,pos,fine=True)
        d3=self.temporal_context(self.enc3(d2),b,t,dates,pos)
        attn=self.attention(d3.unflatten(0,(b,t)),dates)
        a,d1,d2,d3=[self.aggregate(v,attn,b,t) for v in [a,d1,d2,d3]]
        z=self.bottleneck(d3)
        up=lambda q,skip:F.interpolate(q,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        z=self.dec2(torch.cat([d2,up(z,d2)],1));z=self.dec1(torch.cat([d1,up(z,d1)],1));z=self.dec0(torch.cat([a,up(z,a)],1))
        logits=self.head(z)
        return (logits,z) if return_features else logits
    def optimizer_groups(self):
        return [dict(params=[p for n,p in self.named_parameters() if n.startswith('fine_')],scale=1.),
                dict(params=[p for n,p in self.named_parameters() if not n.startswith('fine_')],scale=.3)]
