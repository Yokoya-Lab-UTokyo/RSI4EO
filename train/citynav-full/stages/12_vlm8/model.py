import torch
from torch import nn
import torch.nn.functional as F

class SpatialPrior(nn.Module):
    """A conditional density over the map, trained with scene-disjoint validation."""
    def __init__(self,width=128,text_dim=4096):
        super().__init__()
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Dropout(.2),nn.Linear(text_dim,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,width*4))
        self.geo=nn.Conv2d(58,width,1)
        self.layers=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(3)])
        self.out=nn.Conv2d(width,1,1)
    def forward(self,base,lms,text):
        n=base.shape[0]
        g=torch.cat((base,lms.flatten(1,2)),1)
        g=g.clamp(-8,8)
        t=self.text(text).reshape(n,4,-1,1,1)
        x=F.gelu(self.geo(g)+t[:,0])
        for i,l in enumerate(self.layers):x=F.gelu(l(x)+t[:,i+1])+x*.25
        return self.out(x)[:,0]

def density_loss(logits,goal,sigma=2.):
    h,w=logits.shape[-2:]
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device),torch.arange(w,device=logits.device),indexing='ij')
    distance=(xx[None]-goal[:,0,None,None])**2+(yy[None]-goal[:,1,None,None])**2
    target=torch.exp(-distance/(2*sigma*sigma))
    target=target/(target.sum((1,2),keepdim=True)+1e-8)
    return -(target*F.log_softmax(logits.flatten(1),dim=1).reshape_as(logits)).sum((1,2)).mean()

def best_pixel(logits,radius=3.,valid=None,tie_break=0.):
    p=F.softmax(logits.flatten(1),dim=1).reshape_as(logits)
    density=p if tie_break else None
    if radius>0:
        r=int(radius+1)
        y,x=torch.meshgrid(torch.arange(-r,r+1,device=p.device),torch.arange(-r,r+1,device=p.device),indexing='ij')
        kernel=((x*x+y*y)<=radius*radius).to(p.dtype)[None,None]
        p=F.conv2d(p[:,None],kernel,padding=r)[:,0]
    if tie_break:p=p+tie_break*density/density.amax((1,2),keepdim=True).clamp_min(1e-12)
    if valid is not None:p=p.masked_fill(~valid,-1)
    idx=p.flatten(1).argmax(1)
    return torch.stack((idx%p.shape[-1],idx//p.shape[-1]),1)

class VisualRefiner(nn.Module):
    def __init__(self,width=96,dilations=(1,2,4),extra_channels=0):
        super().__init__()
        self.extra_channels=extra_channels
        self.vision=nn.Sequential(nn.Conv2d(1024,width,1),nn.GroupNorm(8,width),nn.GELU())
        self.text=nn.Sequential(nn.LayerNorm(4096),nn.Dropout(.25),nn.Linear(4096,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,width*3))
        self.geo=nn.Conv2d(62+extra_channels,width,1)
        self.layers=nn.ModuleList([nn.Conv2d(width,width,3,padding=d,dilation=d) for d in dilations])
        self.norms=nn.ModuleList([nn.GroupNorm(8,width) for _ in range(3)])
        self.out=nn.Conv2d(width,1,1)
        self.log_scale=nn.Parameter(torch.tensor(0.))
    def forward(self,base,lms,text,vision,gsam,mask,prior,extra=None):
        n=base.shape[0]
        txt=self.text(text).reshape(n,3,-1,1,1)
        geo=torch.cat((base,lms.flatten(1,2),gsam*mask,mask,prior[:,None]/10),1)
        if self.extra_channels:geo=torch.cat((geo,extra*mask),1)
        v=self.vision(vision*mask)*mask
        x=F.gelu(v+self.geo(geo.clamp(-8,8)))
        for i,(layer,norm) in enumerate(zip(self.layers,self.norms)):
            x=F.gelu(norm(layer(x))+txt[:,i])+x*.5
        residual=self.out(x)[:,0]
        return prior*self.log_scale.exp().clamp(.5,2)+residual*mask[:,0]
