"""A neural specialist refines class identities within a fixed crop family."""
import torch
from torch import nn
from utformer import UTFormer


class GroupExpert(nn.Module):
    def __init__(self,width=96,classes=(2,4,6,10,11,17),blend=.6,**kwargs):
        super().__init__();self.core=UTFormer(width=width);self.expert=UTFormer(width=width)
        self.group_classes=list(classes);self.blend=blend
        for p in self.core.parameters():p.requires_grad_(False)
    def train(self,mode=True):
        super().train(mode);self.core.eval();return self
    def forward(self,x,dates):
        logits=self.expert(x,dates)
        if self.training:return logits
        base=self.core(x,dates).float().softmax(1)
        group=base[:,self.group_classes]
        probability=logits[:,self.group_classes].float().softmax(1)*group.sum(1,keepdim=True)
        result=base.clone()
        result[:,self.group_classes]=group*(1-self.blend)+probability*self.blend
        return result.clamp_min(1e-8).log()
    def optimizer_groups(self):return self.expert.parameters()
