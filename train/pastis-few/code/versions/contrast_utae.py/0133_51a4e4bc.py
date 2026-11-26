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
        anchors=[];targets=[]
        for c in range(19):
            idx=torch.where(y==c)[0]
            if len(idx):
                idx=idx[torch.randperm(len(idx),device=f.device)[:256]]
                with torch.no_grad():
                    mean=f[idx].mean(0)
                    if self.ready[c]:self.prototypes[c].lerp_(mean,.1)
                    else:self.prototypes[c].copy_(mean);self.ready[c]=True
                if c:
                    anchors.append(f[idx]);targets.append(y[idx])
            if c and self.ready[c]:
                ui=torch.where((uy==c)&(conf>.9))[0]
                if len(ui):
                    ui=ui[torch.randperm(len(ui),device=f.device)[:128]]
                    anchors.append(u[ui]);targets.append(uy[ui])
        if not anchors or self.ready.sum()<2:return f.sum()*0
        a=torch.cat(anchors);target=torch.cat(targets)
        logits=a@F.normalize(self.prototypes.detach(),dim=1).T/.15
        logits=logits.masked_fill(~self.ready[None],-10000.)
        return F.cross_entropy(logits,target)
