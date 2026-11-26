"""Wider signed-range matcher, trained with globally aligned LiDAR supervision."""
import torch
import torch.nn.functional as F
from stereo import Stereo,build_volume

class StereoAligned(Stereo):
    def __init__(self,backbone='resnet34',channels=24,pretrained=True,refine=True):
        super().__init__(backbone,channels,pretrained,refine)
        self.dmin,self.dmax=-40,24;self.base_min,self.base_max=-40,24
        self.candidates=torch.arange(-40,24,dtype=torch.float32).reshape(1,64,1,1)
    def forward(self,left,right,return_prob=False):
        b=left.shape[0];f,fc,ctx,sl=self.features(torch.cat([left,right],0))
        vol=build_volume(f[:b],f[b:],fc[:b],fc[b:],self.dmin,self.dmax)
        x=self.stem(vol);x=F.relu(x+self.res(x),inplace=True)
        a=self.hg1(x);z=self.hg2(a)
        c0=self.head0(x).squeeze(1);c1=self.head1(a).squeeze(1)+c0;c2=self.head2(z).squeeze(1)+c1
        d4=self.regress(c2);final=self.refine(d4,ctx[:b],sl[:b],sl[b:],left,right)
        if self.training or return_prob:return {'preds':[F.interpolate(self.regress(c),size=left.shape[-2:],mode='bilinear',align_corners=False)*4 for c in [c0,c1,c2]]+[final],'logits':c2}
        return final
