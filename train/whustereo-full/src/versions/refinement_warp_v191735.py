"""Neural disparity fusion with learned subpixel boundary alignment and residual correction."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from refinement_model import FusionRefiner
class WarpRefiner(FusionRefiner):
 def __init__(self,teachers=3,norm='batch'):
  super().__init__(teachers,norm);self.flow=nn.Conv2d(24,2,3,padding=1);nn.init.zeros_(self.flow.weight);nn.init.zeros_(self.flow.bias)
 def forward(self,left,warped,physical,preds,dino):
  x=torch.cat([left,warped,left-warped,physical/64,preds/64,preds.std(1,keepdim=True,unbiased=False)/8],1)
  a=self.enc0(x);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c);e=self.enc4(d);di=self.dino(dino)
  if di.shape[-2:]!=e.shape[-2:]:di=F.interpolate(di,size=e.shape[-2:],mode='bilinear',align_corners=False)
  e=self.fuse(torch.cat([e,di],1))
  for skip,layer in [(d,self.dec3),(c,self.dec2),(b,self.dec1),(a,self.dec0)]:e=layer(torch.cat([F.interpolate(e,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  out=self.out(e).float();weights=out[:,:-1].softmax(1);base=(weights*preds.float()).sum(1,keepdim=True)
  flow=3*torch.tanh(self.flow(e).float());bs,_,h,w=base.shape
  yy,xx=torch.meshgrid(torch.arange(h,device=base.device,dtype=torch.float32),torch.arange(w,device=base.device,dtype=torch.float32),indexing='ij')
  grid=torch.stack([2*(xx[None]+flow[:,0])/max(w-1,1)-1,2*(yy[None]+flow[:,1])/max(h-1,1)-1],-1)
  warped_base=F.grid_sample(base,grid,padding_mode='border',align_corners=True)
  return warped_base+8*torch.tanh(out[:,-1:])
