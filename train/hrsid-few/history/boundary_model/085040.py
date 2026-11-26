import torch
from torch import nn
from torch.nn import functional as F
class Conv(nn.Sequential):
    def __init__(self,ci,co):super().__init__(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU(),nn.Conv2d(co,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
class BoundaryNet(nn.Module):
    def __init__(self):
        super().__init__();self.c0=Conv(2,24);self.c1=Conv(24,48);self.c2=Conv(48,64);self.c3=Conv(64,96);self.u2=Conv(160,64);self.u1=Conv(112,48);self.u0=Conv(72,24);self.head=nn.Conv2d(24,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        a=self.c0(x);b=self.c1(F.avg_pool2d(a,2));c=self.c2(F.avg_pool2d(b,2));d=self.c3(F.avg_pool2d(c,2));d=self.u2(torch.cat([F.interpolate(d,c.shape[-2:],mode='bilinear',align_corners=False),c],1));d=self.u1(torch.cat([F.interpolate(d,b.shape[-2:],mode='bilinear',align_corners=False),b],1));d=self.u0(torch.cat([F.interpolate(d,a.shape[-2:],mode='bilinear',align_corners=False),a],1));prior=x[:,1:2].clamp(.01,.99);return torch.logit(prior)+self.head(d)

from seg_model import ShipUNet
class ResNetBoundary(ShipUNet):
    def __init__(self,arch='r18'):super().__init__(False,arch)
    def forward(self,x):return torch.logit(x[:,1:2].clamp(.01,.99))+super().forward(x[:,[0,0,1]])[:,:1]

class DinoBoundary(nn.Module):
    def __init__(self,arch='dino2_ft'):
        super().__init__()
        from refine_model import Refiner
        self.refiner=Refiner(False,arch)
    def forward(self,x):
        correction,_=self.refiner(x[:,[0,0,1]])
        return torch.logit(x[:,1:2].clamp(.01,.99))+correction
    def load_state_dict(self,state_dict,strict=True,assign=False):
        return super().load_state_dict(state_dict,strict=False,assign=assign)

def build_boundary(arch='small'):
    if arch in ('dino_ft','dino2_ft'):return DinoBoundary(arch)
    return ResNetBoundary(arch) if arch in ('r18','r34') else BoundaryNet()
