"""Shared frame encoder, temporal translator, and shared future-frame decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from nowcast import ResBlock,Attention,warp,THRESHOLDS
from advective_model import advect_features
from multiscale_attention import SpatialTransformer

class HistoryAttention(nn.Module):
    def __init__(self,channels,depth=2):
        super().__init__()
        self.positions=nn.Parameter(torch.randn(13,channels)*.02)
        self.blocks=nn.ModuleList([nn.ModuleList([nn.LayerNorm(channels),nn.MultiheadAttention(channels,4,batch_first=True),nn.LayerNorm(channels),nn.Sequential(nn.Linear(channels,channels*4),nn.GELU(),nn.Linear(channels*4,channels))]) for _ in range(depth)])
    def forward(self,features,flow,b):
        _,c,h,w=features.shape;t=13
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=flow.device),torch.linspace(-1,1,w,device=flow.device),indexing='ij')
        grid=torch.stack((xx,yy),-1)[None,None]
        motion=F.interpolate(flow.float(),(h,w),mode='bilinear',align_corners=False)*(w/(2*flow.shape[-1]))
        age=torch.arange(12,-1,-1,device=flow.device,dtype=torch.float32)[None,:,None,None,None]
        scale=flow.new_tensor([2/(w-1),2/(h-1)])[None,None,None,None]
        grid=grid+motion.permute(0,2,3,1)[:,None]*age*scale
        aligned=F.grid_sample(features.float(),grid.reshape(b*t,h,w,2),align_corners=True,padding_mode='zeros')
        z=F.avg_pool2d(aligned,4);hh,ww=z.shape[-2:]
        z=z.reshape(b,t,c,hh,ww).permute(0,3,4,1,2).reshape(b*hh*ww,t,c)+self.positions
        for norm,attention,norm2,mlp in self.blocks:
            q=norm(z);z=z+attention(q,q,q,need_weights=False)[0];z=z+mlp(norm2(z))
        z=z.reshape(b,hh,ww,t,c).permute(0,3,4,1,2).reshape(b,t*c,hh,ww)
        return F.interpolate(z,(h,w),mode='bilinear',align_corners=False)

class SimNowcaster(nn.Module):
    def __init__(self,width=32,history_attention=0,**unused):
        super().__init__()
        self.config={'architecture':'simvp','width':width,'history_attention':history_attention}
        self.motion=True
        self.frame_stem=nn.Sequential(nn.Conv2d(4,width,3,padding=1,bias=False),nn.GroupNorm(8,width),nn.SiLU(),ResBlock(width,width))
        self.frame_down=nn.Sequential(nn.Conv2d(width,width*2,3,stride=2,padding=1),ResBlock(width*2,width*2))
        ch=[width*4,width*8,width*12,width*16]
        self.stem=nn.Sequential(nn.Conv2d(13*width*2+12*16+2,ch[0],1,bias=False),nn.GroupNorm(16,ch[0]),nn.SiLU())
        self.history_attention=HistoryAttention(width*2,history_attention) if history_attention else None
        if history_attention:
            self.history_project=nn.Conv2d(13*width*2,ch[0],1)
            nn.init.zeros_(self.history_project.weight);nn.init.zeros_(self.history_project.bias)
        self.enc=nn.ModuleList([nn.Sequential(ResBlock(c,c),ResBlock(c,c)) for c in ch])
        self.down=nn.ModuleList([nn.Conv2d(a,b,3,stride=2,padding=1) for a,b in zip(ch[:-1],ch[1:])])
        self.attn=nn.Sequential(SpatialTransformer(ch[-1],positional=True),SpatialTransformer(ch[-1],positional=True))
        self.up=nn.ModuleList([nn.Sequential(ResBlock(ch[i+1]+ch[i],ch[i]),ResBlock(ch[i],ch[i])) for i in range(2,-1,-1)])
        self.project=nn.Conv2d(ch[0],12*width*2,1)
        self.time=nn.Parameter(torch.zeros(12,width*2))
        self.temporal=nn.ModuleList([ResBlock(width*2,width*2) for _ in range(3)])
        self.expand=nn.Conv2d(width*2,width*4,1)
        self.refine=nn.Sequential(ResBlock(width*2+1,width),ResBlock(width,width))
        self.head=nn.Conv2d(width,7*4,1)
        self.flowhead=nn.Conv2d(width,2,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.flowhead.weight);nn.init.zeros_(self.flowhead.bias)
        self.register_buffer('thresholds',torch.tensor(THRESHOLDS,dtype=torch.float32)/255)
        self.width=width
    def forward(self,x,flow):
        b,t,h,w=x.shape
        frames=x.reshape(b*t,1,h,w)
        high=self.frame_stem(F.pixel_unshuffle(frames,2))
        low=self.frame_down(high)
        context=self.history_attention(low,flow,b) if self.history_attention is not None else None
        high=high.reshape(b,t,self.width,h//2,w//2)
        low=low.reshape(b,t*self.width*2,h//4,w//4)
        base=warp(x[:,-1:],flow)
        z=self.stem(torch.cat((low,F.pixel_unshuffle(base.to(low.dtype),4),F.avg_pool2d(flow,2).to(low.dtype)/8),1))
        if context is not None:z=z+self.history_project(context.to(z.dtype))
        skips=[]
        for i,enc in enumerate(self.enc):
            z=enc(z);skips.append(z)
            if i<3:z=self.down[i](z)
        z=self.attn(z)
        for up,s in zip(self.up,reversed(skips[:-1])):
            z=up(torch.cat((F.interpolate(z,size=s.shape[-2:],mode='bilinear',align_corners=False),s),1))
        z=self.project(z).reshape(b,12,self.width*2,h//4,w//4)+self.time[None,:,:,None,None]
        for block in self.temporal:
            c=self.width//2
            left=torch.cat((z[:,1:,:c],z[:,-1:,:c]),1)
            right=torch.cat((z[:,:1,c:2*c],z[:,:-1,c:2*c]),1)
            z=block(torch.cat((left,right,z[:,:,2*c:]),2).reshape(b*12,self.width*2,h//4,w//4)).reshape(b,12,self.width*2,h//4,w//4)
        z=F.pixel_shuffle(self.expand(z.reshape(b*12,self.width*2,h//4,w//4)),2)
        leads=torch.arange(1,13,device=x.device,dtype=torch.float32)
        last=advect_features(high[:,-1],flow,leads)
        coarse=F.avg_pool2d(base.reshape(b*12,1,h,w),2).to(z.dtype)
        z=self.refine(torch.cat((z,last,coarse),1))
        out=F.pixel_shuffle(self.head(z),2).reshape(b,12,7,h,w)
        correction=torch.tanh(self.flowhead(z)).reshape(b,24,h//2,w//2)*8
        adv=warp(x[:,-1:],flow,correction=correction)
        baseline=((adv[:,:,None]-self.thresholds.view(1,1,6,1,1))/.10).clamp(-4,4)
        decay=torch.linspace(1.,.65,12,device=x.device).view(1,12,1,1,1)
        return out[:,:,:6]+baseline*decay,adv+out[:,:,6]*.25,adv
