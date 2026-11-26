"""Temporal segmentation with a learned radial-basis spectral branch."""
import torch
from torch import nn
from torch.nn import functional as F
from utae import UTAE
from seasonal import conv,Block

class SeasonalCompositor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('raw_mean',torch.tensor([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639],dtype=torch.float32))
        self.register_buffer('raw_std',torch.tensor([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299],dtype=torch.float32))
        self.register_buffer('mean',torch.tensor([400,650,650,1000,1900,2400,2700,2700,1900,1200],dtype=torch.float32))
        self.register_buffer('scale',torch.tensor([800,900,1100,1100,1300,1400,1500,1500,1300,1200],dtype=torch.float32))
        self.register_buffer('grid',torch.arange(19,410,15,dtype=torch.float32))
        g=torch.exp(-.5*torch.arange(-3,4,dtype=torch.float32)**2);g/=g.sum();self.register_buffer('kernel',(g[:,None]*g[None,:])[None,None])
    def forward(self,x,dates):
        b,t,c,h,w=x.shape
        raw=x[:,:,:10].float()*self.raw_std[None,None,:,None,None]+self.raw_mean[None,None,:,None,None]
        def blur(z):return F.conv2d(F.pad(z.flatten(0,1)[:,None],(3,3,3,3),mode='replicate'),self.kernel).reshape(b,t,h,w)
        blue,nir,red=[blur(raw[:,:,i]) for i in [0,6,2]]
        white=((blue/(red.clamp_min(0)+200)-.5)/.3).clamp(0,1)*torch.sigmoid((nir-3000)/600)
        quality=torch.exp(-torch.relu(blue-900)/750*white)*torch.sigmoid((nir-500)/180)*torch.sigmoid((blue+100)/100)
        quality=quality.clamp_min(1e-5)
        dt=(dates[:,None,:]-self.grid[None,:,None]).abs()
        wt=(torch.exp(-.5*(dt/10)**2)+.015*torch.exp(-dt/45))[:,:,:,None,None]*quality[:,None]
        z=torch.einsum('bkthw,btchw->bkchw',wt,raw.clamp(-300,9000))/wt.sum(2).clamp_min(1e-8)[:,:,None]
        red,green,nir,re,swir=[z[:,:,i] for i in [2,1,6,4,8]]
        ratio=lambda a,b:(a-b)/(a+b+200)
        vi=torch.stack([ratio(nir,red),ratio(nir,swir),ratio(nir,re),ratio(green,swir)],2)*2-.4
        z=torch.cat([(z-self.mean[None,None,:,None,None])/self.scale[None,None,:,None,None],vi],2).flatten(1,2)
        return torch.nan_to_num(z,nan=0.,posinf=5.,neginf=-5.).clamp(-5,6)

class ProtoUTAE(nn.Module):
    def __init__(self,width=48,prototypes=384,components=96,core_config=None,**kwargs):
        super().__init__()
        if core_config:
            from networks import build_model
            self.core=build_model(core_config)
        else:self.core=UTAE(width=width)
        self.compositor=SeasonalCompositor()
        self.register_buffer('feature_mean',torch.zeros(378))
        self.register_buffer('projection',torch.zeros(components,378))
        self.centers=nn.Parameter(torch.zeros(prototypes,components));self.log_variance=nn.Parameter(torch.zeros(prototypes))
        self.embed=nn.Sequential(nn.Conv2d(prototypes,32,1,bias=False),nn.BatchNorm2d(32),nn.GELU())
        self.refine=nn.Sequential(conv(width+32,64,1),Block(64,32),nn.Dropout2d(.1),nn.Conv2d(32,19,1))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
    def forward(self,x,dates):
        logits,feat=self.core(x,dates,return_features=True)
        with torch.autocast('cuda',enabled=False):
            z=self.compositor(x.float(),dates.float())
            z=F.conv2d(z-self.feature_mean[None,:,None,None],self.projection[:,:,None,None])
            dist=(z.square().sum(1,keepdim=True)+self.centers.square().sum(1)[None,:,None,None]-2*F.conv2d(z,self.centers[:,:,None,None])).clamp_min(0)
            basis=torch.exp(-.5*dist/self.log_variance.exp().clamp(.1,100)[None,:,None,None])
        detail=self.embed(basis)
        return logits+self.refine(torch.cat([feat,detail],1))
    def optimizer_groups(self):
        groups=[{'params':[],'scale':1.},{'params':[],'scale':.2}]
        for name,p in self.named_parameters():groups[1 if name.startswith('core.') else 0]['params'].append(p)
        return groups
