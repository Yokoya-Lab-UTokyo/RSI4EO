"""Calendar-conditioned regional residual over a trained temporal network."""
import torch
from torch import nn


class RegionUTAE(nn.Module):
    def __init__(self,core_config,calendars,width=96,n_outputs=19,**kwargs):
        super().__init__()
        from networks import build_model
        self.core=build_model(core_config)
        calendar=torch.full((len(calendars),max(map(len,calendars))),10000.)
        for i,row in enumerate(calendars):calendar[i,:len(row)]=torch.tensor(row)
        self.register_buffer('calendars',calendar)
        self.register_buffer('shifts',torch.arange(-6.,7.))
        self.region_weight=nn.Parameter(torch.zeros(len(calendars),n_outputs,width))
        self.region_bias=nn.Parameter(torch.zeros(len(calendars),n_outputs))

    def region(self,dates):
        valid=dates>-1000
        # Match the observation calendar, allowing the training date jitter.
        distance=(dates[:,None,None,:,None]+self.shifts[None,:,None,None,None]
                  -self.calendars[None,None,:,None,:]).abs().amin(-1)
        affinity=torch.exp(-distance.square()/2)*valid[:,None,None,:]
        score=(affinity.sum(-1)/valid.sum(-1).clamp_min(1)[:,None,None]).amax(1)
        return score.argmax(1)

    def forward(self,x,dates,return_features=False):
        logits,features=self.core(x,dates,return_features=True)
        region=self.region(dates)
        residual=torch.einsum('bchw,bkc->bkhw',features,self.region_weight[region])
        logits=logits+residual+self.region_bias[region,:,None,None]
        return (logits,features) if return_features else logits

    def optimizer_groups(self):
        return [{'params':self.core.parameters(),'scale':.3},
                {'params':[self.region_weight,self.region_bias],'scale':1.}]
