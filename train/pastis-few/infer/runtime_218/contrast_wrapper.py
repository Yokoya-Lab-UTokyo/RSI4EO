"""Training-only class prototype regularization for temporal encoders."""
import torch
from torch import nn
from torch.nn import functional as F
from contrast_utae import ContrastUTAE


class ContrastWrapper(nn.Module):
    def __init__(self,base_config,width=96,**kwargs):
        super().__init__()
        from networks import build_model
        self.core=build_model(base_config)
        self.project=nn.Sequential(nn.Conv2d(width,96,1,bias=False),nn.BatchNorm2d(96),nn.GELU(),nn.Conv2d(96,64,1))
        self.register_buffer('prototypes',torch.zeros(19,64))
        self.register_buffer('ready',torch.zeros(19,dtype=torch.bool))
    def forward(self,x,dates,return_features=False):
        if not return_features:return self.core(x,dates)
        logits,z=self.core(x,dates,return_features=True)
        return logits,F.normalize(self.project(z).float(),dim=1)
    contrast_loss=ContrastUTAE.contrast_loss
    def optimizer_groups(self):
        return [dict(params=self.core.parameters(),scale=.3),dict(params=self.project.parameters(),scale=1.)]
