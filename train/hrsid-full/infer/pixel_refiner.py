"""A neural correction of instance boundaries at the original pixel resolution."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from refiner import make_input

class Block(nn.Sequential):
    def __init__(self,ci,co,stride=1):
        super().__init__(nn.Conv2d(ci,co,3,stride=stride,padding=1,bias=False),nn.GroupNorm(8,co),nn.SiLU(),
                         nn.Conv2d(co,co,3,padding=1,bias=False),nn.GroupNorm(8,co),nn.SiLU())

class PixelRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Block(5,32);self.b=Block(32,64,2);self.c=Block(64,128,2)
        self.d=Block(192,64);self.e=Block(96,32);self.out=nn.Conv2d(32,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,image,prob):
        a=self.a(torch.cat([image,prob],1));b=self.b(a);c=self.c(b)
        d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        e=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return torch.logit(prob.clamp(.005,.995))+self.out(e)

def pixel_input(gray,box,origin,shape,raw=False):
    ysize,xsize=shape;x0,y0=origin
    # Align SAR samples to the canonical contour phase used by the mask model.
    shift=0. if raw else .5
    patch=cv2.warpAffine(gray,np.array([[1,0,-x0-shift],[0,1,-y0-shift]],np.float32),(xsize,ysize),flags=cv2.INTER_LINEAR,borderValue=0)
    xs=x0+np.arange(xsize,dtype=np.float32)+.5+shift;ys=y0+np.arange(ysize,dtype=np.float32)+.5+shift
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    sx,sy=max((box[2]-box[0])*.55,2.),max((box[3]-box[1])*.55,2.)
    prompt=np.exp(-.5*(((xs[None,:]-cx)/sx)**2+((ys[:,None]-cy)/sy)**2))
    return make_input(patch,prompt)
