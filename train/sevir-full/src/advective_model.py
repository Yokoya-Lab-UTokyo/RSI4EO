"""Shared lead-conditioned decoder with motion-warped multiscale neural features."""
import torch
from torch import nn
from torch.nn import functional as F
from nowcast import ResBlock,Attention,warp,align_history,THRESHOLDS


def advect_features(feature,flow,leads):
    b,c,h,w=feature.shape
    n=len(leads)
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=feature.device),torch.linspace(-1,1,w,device=feature.device),indexing='ij')
    grid=torch.stack((xx,yy),-1)[None,None]
    f=F.interpolate(flow.float(),(h,w),mode='bilinear',align_corners=False)
    # Flow represents full-resolution displacement per timestep; normalize by original size.
    g=grid+f.permute(0,2,3,1)[:,None]*leads[None,:,None,None,None]*(2/(flow.shape[-1]*2-1))
    feat=feature.float()[:,None].expand(-1,n,-1,-1,-1).reshape(b*n,c,h,w)
    return F.grid_sample(feat,g.reshape(b*n,h,w,2),align_corners=True,padding_mode='zeros').to(feature.dtype)

class LeadBlock(nn.Module):
    def __init__(self,cin,cout,emb=128):
        super().__init__()
        self.block=ResBlock(cin,cout)
        self.affine=nn.Linear(emb,cout*2)
        nn.init.zeros_(self.affine.weight);nn.init.zeros_(self.affine.bias)
    def forward(self,x,t):
        x=self.block(x);a,b=self.affine(t).chunk(2,-1)
        return x*(1+a[:,:,None,None])+b[:,:,None,None]

class AdvectiveNowcaster(nn.Module):
    def __init__(self,width=48,decoder=32,input_extrapolation=False,**unused):
        super().__init__()
        self.config={'architecture':'advective','width':width,'decoder':decoder,'input_extrapolation':input_extrapolation}
        self.input_extrapolation=input_extrapolation
        self.motion=True
        ch=[width,width*2,width*4,width*6,width*8]
        self.stem=nn.Sequential(nn.Conv2d(13*4+7*4+2+(12*4 if input_extrapolation else 0),ch[0],3,padding=1,bias=False),nn.GroupNorm(8,ch[0]),nn.SiLU())
        self.enc=nn.ModuleList([nn.Sequential(ResBlock(c,c),ResBlock(c,c)) for c in ch])
        self.down=nn.ModuleList([nn.Conv2d(a,b,3,stride=2,padding=1) for a,b in zip(ch[:-1],ch[1:])])
        self.attn=Attention(ch[-1])
        dc=[decoder,decoder*2,decoder*3,decoder*4,decoder*6]
        self.compress=nn.ModuleList([nn.Conv2d(c,d,1) for c,d in zip(ch,dc)])
        self.tembed=nn.Sequential(nn.Linear(16,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.bottom=LeadBlock(dc[-1]*2,dc[-1])
        self.up=nn.ModuleList([LeadBlock(dc[i+1]+dc[i]*2,dc[i]) for i in range(3,-1,-1)])
        self.head=nn.Conv2d(dc[0],7*4,1)
        self.flowhead=nn.Conv2d(dc[0],2,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.flowhead.weight);nn.init.zeros_(self.flowhead.bias)
        self.register_buffer('thresholds',torch.tensor(THRESHOLDS,dtype=torch.float32)/255)
    def forward(self,x,flow,leads=None):
        b,_,h,w=x.shape
        if leads is None:leads=torch.arange(1,13,device=x.device,dtype=torch.float32)
        n=len(leads)
        aligned=align_history(x,flow)
        if self.input_extrapolation:
            base=warp(x[:,-1:],flow)
            inputs=torch.cat((F.pixel_unshuffle(x,2),F.pixel_unshuffle(base.to(x.dtype),2),flow.to(x.dtype)/8,F.pixel_unshuffle(aligned.to(x.dtype),2)),1)
        else:
            inputs=torch.cat((F.pixel_unshuffle(x,2),F.pixel_unshuffle(aligned.to(x.dtype),2),flow.to(x.dtype)/8),1)
        z=self.stem(inputs)
        skips=[]
        for i,enc in enumerate(self.enc):
            z=enc(z)
            if i==4:z=self.attn(z)
            skips.append(self.compress[i](z))
            if i<4:z=self.down[i](z)
        freq=2**torch.arange(8,device=x.device,dtype=torch.float32)
        t=leads[:,None]/12*freq[None]*torch.pi
        t=self.tembed(torch.cat((t.sin(),t.cos()),-1).to(z.dtype))
        t=t[None].expand(b,-1,-1).reshape(b*n,-1)
        future=[]
        for s in skips:
            adv=advect_features(s,flow,leads)
            static=s[:,None].expand(-1,n,-1,-1,-1).reshape(b*n,*s.shape[1:])
            future.append(torch.cat((adv,static),1))
        z=self.bottom(future[-1],t)
        for up,s in zip(self.up,reversed(future[:-1])):
            z=up(torch.cat((F.interpolate(z,size=s.shape[-2:],mode='bilinear',align_corners=False),s),1),t)
        out=F.pixel_shuffle(self.head(z),2).reshape(b,n,7,h,w)
        # Train/evaluate all twelve leads through the same decoder; maintain the standard interface.
        correction=torch.tanh(self.flowhead(z)).reshape(b,n*2,h//2,w//2)*8
        if n==12 and torch.equal(leads,torch.arange(1,13,device=x.device)):
            adv=warp(x[:,-1:],flow,correction=correction)
        else:
            # Selected leads are useful for efficient random-horizon training.
            adv=advect_features(x[:,-1:],flow,leads).reshape(b,n,h,w)
        base=((adv[:,:,None]-self.thresholds.view(1,1,6,1,1))/.10).clamp(-4,4)
        decay=(1-.35*(leads-1)/11).view(1,n,1,1,1)
        logits=out[:,:,:6]+base*decay
        mean=adv+out[:,:,6]*.25
        return logits,mean,adv
