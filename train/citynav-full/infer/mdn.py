"""A continuous target density on top of a trained multimodal encoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class PointDensity(nn.Module):
    def __init__(self,hidden=2560,components=8):
        super().__init__();self.components=components
        self.net=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,components*6+1))
        nn.init.normal_(self.net[-1].weight,std=.002)
        with torch.no_grad():
            self.net[-1].bias.zero_();b=self.net[-1].bias[:-1].view(components,6)
            b[:,:2]=torch.randn(components,2)*.1+.5;b[:,2:4]=-1.4
    def forward(self,h):
        raw=self.net(h.float());p=raw[:,:-1].reshape(-1,self.components,6)
        return p[:,:,:2],p[:,:,2:4].clamp(-3.8,1.).exp(),p[:,:,4].tanh()*.9,p[:,:,5].log_softmax(-1),raw[:,-1]

def log_density(params,points):
    mu,scale,rho,weights,_=params
    while mu.ndim<points.ndim+1:
        mu=mu.unsqueeze(1);scale=scale.unsqueeze(1);rho=rho.unsqueeze(1);weights=weights.unsqueeze(1)
    z=(points.unsqueeze(-2)-mu)/scale
    c=(1-rho*rho).clamp_min(.05)
    quadratic=(z[...,0]**2+z[...,1]**2-2*rho*z[...,0]*z[...,1])/c
    lp=-.5*quadratic-scale.log().sum(-1)-.5*c.log()-math.log(2*math.pi)+weights
    return lp.logsumexp(-1)

def loss_density(params,targets,visible):
    nll=-log_density(params,targets).mean()
    bce=F.binary_cross_entropy_with_logits(params[-1],visible)
    return nll+.25*bce

def average_densities(first,second):
    """An equally weighted mixture of two frozen predictive distributions."""
    mu=torch.cat((first[0],second[0]),dim=1)
    scale=torch.cat((first[1],second[1]),dim=1)
    rho=torch.cat((first[2],second[2]),dim=1)
    weights=torch.cat((first[3],second[3]),dim=1)-math.log(2.)
    visible=(first[4].sigmoid()+second[4].sigmoid())*.5
    return mu,scale,rho,weights,torch.logit(visible.clamp(1e-6,1-1e-6))

def predict_point(params,sides):
    device=params[0].device;n=params[0].shape[0];size=88
    grid=(torch.arange(size,device=device)+.5)/size*2.2-.6
    y,x=torch.meshgrid(grid,grid,indexing='ij');xy=torch.stack((x,y),-1).reshape(1,-1,2).expand(n,-1,-1)
    p=log_density(params,xy).softmax(-1).reshape(n,size,size)
    result=[]
    for i,side in enumerate(sides):
        radius=18./float(side)*size/2.2;r=int(radius+1)
        yy,xx=torch.meshgrid(torch.arange(-r,r+1,device=device),torch.arange(-r,r+1,device=device),indexing='ij')
        kernel=((xx*xx+yy*yy)<=radius*radius).float()[None,None]
        mass=F.conv2d(p[i:i+1,None],kernel,padding=r)[0,0];k=mass.flatten().argmax()
        result.append(torch.stack((grid[k%size],grid[k//size])))
    return torch.stack(result),params[-1].sigmoid()
