"""Image- and DINO-guided neural fusion/refinement of calibrated stereo predictions."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from stereo import conv2,Res2

class PixelNorm(nn.Module):
    def __init__(self,channels):
        super().__init__();self.weight=nn.Parameter(torch.ones(channels));self.bias=nn.Parameter(torch.zeros(channels))
    def forward(self,x):
        y=F.layer_norm(x.permute(0,2,3,1).float(),(x.shape[1],),self.weight,self.bias,1e-5)
        return y.to(x.dtype).permute(0,3,1,2).contiguous()

def replace_norm(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm2d):setattr(module,name,PixelNorm(child.num_features))
        else:replace_norm(child)

class FusionRefiner(nn.Module):
    def __init__(self,teachers=2,norm='batch'):
        super().__init__();self.config={'teachers':teachers,'norm':norm}
        self.enc0=nn.Sequential(conv2(teachers+5,24),Res2(24))
        self.enc1=nn.Sequential(conv2(24,32,s=2),Res2(32))
        self.enc2=nn.Sequential(conv2(32,64,s=2),Res2(64))
        self.enc3=nn.Sequential(conv2(64,96,s=2),Res2(96))
        self.enc4=nn.Sequential(conv2(96,128,s=2),Res2(128))
        self.dino=nn.Sequential(conv2(2048,64,1),Res2(64))
        self.fuse=nn.Sequential(conv2(192,128),Res2(128))
        self.dec3=nn.Sequential(conv2(128+96,96),Res2(96))
        self.dec2=nn.Sequential(conv2(96+64,64),Res2(64))
        self.dec1=nn.Sequential(conv2(64+32,32),Res2(32))
        self.dec0=nn.Sequential(conv2(32+24,24),Res2(24))
        self.out=nn.Conv2d(24,teachers+1,3,padding=1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        if norm=='pixel':replace_norm(self)
    def forward(self,left,warped,physical,preds,dino):
        x=torch.cat([left,warped,left-warped,physical/64,preds/64,preds.std(1,keepdim=True,unbiased=False)/8],1)
        a=self.enc0(x);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c);e=self.enc4(d)
        di=self.dino(dino)
        if di.shape[-2:]!=e.shape[-2:]:di=F.interpolate(di,size=e.shape[-2:],mode='bilinear',align_corners=False)
        e=self.fuse(torch.cat([e,di],1))
        for skip,layer in [(d,self.dec3),(c,self.dec2),(b,self.dec1),(a,self.dec0)]:
            e=layer(torch.cat([F.interpolate(e,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        out=self.out(e).float();weights=out[:,:-1].softmax(1);delta=8*torch.tanh(out[:,-1:])
        return (weights*preds.float()).sum(1,keepdim=True)+delta
