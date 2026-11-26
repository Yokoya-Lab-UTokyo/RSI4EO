"""DINOv3 satellite context fusion for the learned stereo matcher."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from stereo import Stereo,Feature,conv2,Res2,build_volume

class DinoFeature(Feature):
    def __init__(self,backbone='resnet18',pretrained=True):
        super().__init__(backbone,pretrained)
        self.dino_proj=nn.Sequential(conv2(2048,128,1),conv2(128,64),Res2(64))
        self.dino8=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),Res2(32))
        self.dino4=nn.Sequential(nn.ConvTranspose2d(32,32,4,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),Res2(32))
        self.out=nn.Sequential(conv2(96,64),Res2(64),nn.Conv2d(64,64,1,bias=False))
    def forward(self,x,dino):
        s=self.shallow(x)
        a=self.layer1(self.pool(self.stem(x.repeat(1,3,1,1))))
        b=self.layer2(a);c=self.layer3(b);d=self.layer4(c)
        fs=[f(t) for f,t in zip(self.lateral,[a,b,c,d])];p=fs[-1]
        for i in (2,1,0):p=self.smooth[i](fs[i]+F.interpolate(p,size=fs[i].shape[-2:],mode='bilinear',align_corners=False))
        di=self.dino4(self.dino8(self.dino_proj(dino)))
        if di.shape[-2:]!=p.shape[-2:]:di=F.interpolate(di,size=p.shape[-2:],mode='bilinear',align_corners=False)
        desc=self.out(torch.cat([p,self.local4(s),di],1))
        return desc,self.cat(desc),self.ctx(desc),s

class StereoDino(Stereo):
    def __init__(self,backbone='resnet18',channels=16,pretrained=True,refine=True):
        super().__init__(backbone,channels,pretrained,refine)
        self.features=DinoFeature(backbone,pretrained)
        self.dino_encoder=None
    def forward(self,left,right,dleft=None,dright=None,return_prob=False):
        if dleft is None:
            if self.dino_encoder is None:
                from dino_features import DinoFeatures
                # Lazily load fixed external encoder; no statistics are learned at inference.
                self.dino_encoder=DinoFeatures().to(left.device).eval()
            dleft=self.dino_encoder(left);dright=self.dino_encoder(right)
        b=left.shape[0];f,fc,ctx,sl=self.features(torch.cat([left,right],0),torch.cat([dleft,dright],0))
        l,r=f[:b],f[b:];lc,rc=fc[:b],fc[b:]
        vol=build_volume(l,r,lc,rc,self.dmin,self.dmax)
        x=self.stem(vol);x=F.relu(x+self.res(x),inplace=True)
        a=self.hg1(x);z=self.hg2(a)
        c0=self.head0(x).squeeze(1);c1=self.head1(a).squeeze(1)+c0;c2=self.head2(z).squeeze(1)+c1
        d4=self.regress(c2)
        final=self.refine(d4,ctx[:b],sl[:b],sl[b:],left,right) if self.refine is not None else F.interpolate(d4,size=left.shape[-2:],mode='bilinear',align_corners=False)*4
        if self.training or return_prob:
            return {'preds':[F.interpolate(self.regress(c),size=left.shape[-2:],mode='bilinear',align_corners=False)*4 for c in [c0,c1,c2]]+[final],'logits':c2}
        return final
