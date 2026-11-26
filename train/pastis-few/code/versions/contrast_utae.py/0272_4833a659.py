"""Temporal segmentation with a training-only regional contrastive objective."""
import torch
from torch import nn
from torch.nn import functional as F
from utae import UTAE

class ContrastUTAE(UTAE):
    def __init__(self,width=48,**kwargs):
        super().__init__(width=width,**kwargs)
        self.project=nn.Sequential(nn.Conv2d(width,96,1,bias=False),nn.BatchNorm2d(96),nn.GELU(),nn.Conv2d(96,64,1))
        self.register_buffer('prototypes',torch.zeros(19,64));self.register_buffer('ready',torch.zeros(19,dtype=torch.bool))
    def forward(self,x,dates,return_features=False):
        if not return_features:return super().forward(x,dates)
        logits,z=super().forward(x,dates,return_features=True)
        return logits,F.normalize(self.project(z).float(),dim=1)
    def contrast_loss(self,features,labels,unfeatures,unlabels,confidence):
        f=features.permute(0,2,3,1).reshape(-1,64);y=labels.flatten()
        u=unfeatures.permute(0,2,3,1).reshape(-1,64);uy=unlabels.flatten();conf=confidence.flatten()
        classes=torch.arange(19,device=f.device)
        def sample(values,target,eligible,limit):
            match=(classes[:,None]==target[None]) & eligible[None]
            scores=torch.rand(match.shape,device=f.device).masked_fill(~match,-1)
            selected,indices=scores.topk(min(limit,len(values)),dim=1)
            return values[indices],selected>=0
        labelled,valid=sample(f,y,y!=19,256)
        with torch.no_grad():
            count=valid.sum(1);mean=(labelled*valid[:,:,None]).sum(1)/count[:,None].clamp_min(1)
            updated=torch.where(self.ready[:,None],self.prototypes*.9+mean*.1,mean)
            self.prototypes.copy_(torch.where((count>0)[:,None],updated,self.prototypes))
            self.ready.logical_or_(count>0)
        unlabelled,uv=sample(u,uy,conf>.9,128)
        valid=valid & (classes[:,None]>0)
        uv=uv & self.ready[:,None] & (classes[:,None]>0)
        a=torch.cat([labelled.flatten(0,1),unlabelled.flatten(0,1)])
        target=torch.cat([classes[:,None].expand_as(valid).flatten(),classes[:,None].expand_as(uv).flatten()])
        weights=torch.cat([valid.flatten(),uv.flatten()]).float()
        logits=a@F.normalize(self.prototypes.detach(),dim=1).T/.15
        logits=logits.masked_fill(~self.ready[None],-10000.)
        loss=(F.cross_entropy(logits,target,reduction='none')*weights).sum()/weights.sum().clamp_min(1)
        return loss*(self.ready.sum()>=2)
