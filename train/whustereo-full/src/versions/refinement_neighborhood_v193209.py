"""Learned selection among neighboring neural disparities for depth-boundary refinement."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from refinement_model import FusionRefiner
class NeighborhoodRefiner(FusionRefiner):
 def __init__(self,teachers=3,norm='batch'):
  super().__init__(teachers,norm);self.out=nn.Conv2d(24,teachers*9+1,3,padding=1)
  nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
  with torch.no_grad():
   self.out.bias[:-1].fill_(-2.)
   for i in range(teachers):self.out.bias[i*9+4]=2.
 def forward(self,left,warped,physical,preds,dino):
  x=torch.cat([left,warped,left-warped,physical/64,preds/64,preds.std(1,keepdim=True,unbiased=False)/8],1)
  a=self.enc0(x);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c);e=self.enc4(d);di=self.dino(dino)
  if di.shape[-2:]!=e.shape[-2:]:di=F.interpolate(di,size=e.shape[-2:],mode='bilinear',align_corners=False)
  e=self.fuse(torch.cat([e,di],1))
  for skip,layer in [(d,self.dec3),(c,self.dec2),(b,self.dec1),(a,self.dec0)]:e=layer(torch.cat([F.interpolate(e,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  out=self.out(e).float();bs,n,h,w=preds.shape
  candidates=F.unfold(F.pad(preds.float(),(2,2,2,2),mode='replicate'),3,dilation=2).reshape(bs,n*9,h,w)
  return (out[:,:-1].softmax(1)*candidates).sum(1,keepdim=True)+8*torch.tanh(out[:,-1:])
