"""Optical-to-SAR feature prediction learned from the supplied paired images."""
import torch
from torch import nn
import torch.nn.functional as F
from advanced_model import Conv


class ExpectedSar(nn.Module):
    def __init__(self):
        super().__init__()
        self.event=nn.Embedding(14,16)
        self.fuse=nn.Sequential(Conv(2064,384,1),Conv(384,384),Conv(384,384))
        self.fine=nn.Conv2d(384,256,1)
        self.coarse=nn.Sequential(Conv(384,384),nn.Conv2d(384,512,1))

    def forward(self,features,event):
        a,b=features[1].detach(),features[3].detach()
        ev=self.event(event)[:,:,None,None].expand(-1,-1,*a.shape[-2:])
        fused=self.fuse(torch.cat([a,b,ev],1))
        return self.fine(fused),self.coarse(F.avg_pool2d(fused,2))
