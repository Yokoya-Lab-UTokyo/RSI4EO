"""Recurrent half-resolution correspondence refinement initialized from a trained cost-volume network."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from stereo import conv2,Res2,build_volume,warp
from stereo_aligned import StereoAligned

class ConvGRU(nn.Module):
    def __init__(self,hidden=64,inp=128):
        super().__init__();self.z=nn.Conv2d(hidden+inp,hidden,3,padding=1);self.r=nn.Conv2d(hidden+inp,hidden,3,padding=1);self.q=nn.Conv2d(hidden+inp,hidden,3,padding=1)
    def forward(self,h,x):
        hx=torch.cat([h,x],1);z=torch.sigmoid(self.z(hx));r=torch.sigmoid(self.r(hx));q=torch.tanh(self.q(torch.cat([r*h,x],1)))
        return (1-z)*h+z*q
class RecurrentRefine(nn.Module):
    def __init__(self,iters=5):
        super().__init__();self.iters=iters
        self.desc=nn.Sequential(conv2(32,32),nn.Conv2d(32,16,1))
        self.context=nn.Sequential(conv2(64,96),Res2(96))
        self.hidden=nn.Conv2d(96,64,3,padding=1);self.context_out=nn.Conv2d(96,64,3,padding=1)
        self.corr=nn.Sequential(nn.Conv2d(27,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,48,3,padding=1),nn.ReLU())
        self.motion=nn.Sequential(nn.Conv2d(5,16,3,padding=1),nn.ReLU())
        self.gru=ConvGRU(64,128);self.delta=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,1,3,padding=1))
        self.mask=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,36,1))
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
    def lookup(self,fl,frs,d):
        b,c,h,w=fl.shape;yy,xx=torch.meshgrid(torch.arange(h,device=fl.device,dtype=torch.float32),torch.arange(w,device=fl.device,dtype=torch.float32),indexing='ij')
        values=[]
        for k,fr in enumerate(frs):
            scale=2**k;hk,wk=fr.shape[-2:];xc=xx[None]-d[:,0].float();yc=yy[None].expand(b,-1,-1)
            gx=(2*(xc[...,None]/scale+torch.arange(-4,5,device=fl.device))/max(wk-1,1)-1)
            gy=(2*(yc[...,None]/scale)/max(hk-1,1)-1).expand_as(gx)
            grid=torch.stack([gx,gy],-1).reshape(b,h,w*9,2)
            sampled=F.grid_sample(fr.float(),grid,align_corners=True,padding_mode='border').reshape(b,c,h,w,9)
            values.append((sampled*fl.float()[...,None]).sum(1).permute(0,3,1,2))
        return torch.cat(values,1)
    def upsample(self,d,hidden):
        b,_,h,w=d.shape;mask=(.25*self.mask(hidden).float()).reshape(b,1,9,2,2,h,w).softmax(2)
        vals=F.unfold(d*2,3,padding=1).reshape(b,1,9,1,1,h,w)
        return (mask*vals).sum(2).permute(0,1,4,2,5,3).reshape(b,1,h*2,w*2)
    def forward(self,d4,ctx,sl,sr,left,right):
        size=sl.shape[-2:];d=F.interpolate(d4.float(),size=size,mode='bilinear',align_corners=False)*2
        fl=F.normalize(self.desc(sl).float(),dim=1);fr=F.normalize(self.desc(sr).float(),dim=1);frs=[fr,F.avg_pool2d(fr,2),F.avg_pool2d(fr,4)]
        context=self.context(torch.cat([sl,F.interpolate(ctx,size=size,mode='bilinear',align_corners=False)],1));hidden=torch.tanh(self.hidden(context));context=F.relu(self.context_out(context))
        li=F.interpolate(left.float(),size=size,mode='bilinear',align_corners=False);ri=F.interpolate(right.float(),size=size,mode='bilinear',align_corners=False)
        outs=[]
        for _ in range(self.iters):
            d=d.detach();corr=self.lookup(fl,frs,d);wr=warp(ri,d)
            motion=self.motion(torch.cat([d/32,li,wr,li-wr,(li-wr).abs()],1))
            inp=torch.cat([context,self.corr(corr),motion],1);hidden=self.gru(hidden,inp);d=d+self.delta(hidden).float();outs.append(self.upsample(d,hidden))
        return outs

class StereoRecurrent(StereoAligned):
    def __init__(self,backbone='resnet34',channels=24,pretrained=True,refine=True,iters=5):
        super().__init__(backbone,channels,pretrained,refine);self.config['iters']=iters;self.refine=RecurrentRefine(iters)
    def forward(self,left,right,return_prob=False):
        b=left.shape[0];f,fc,ctx,sl=self.features(torch.cat([left,right],0))
        vol=build_volume(f[:b],f[b:],fc[:b],fc[b:],self.dmin,self.dmax)
        x=self.stem(vol);x=F.relu(x+self.res(x),inplace=True);a=self.hg1(x);z=self.hg2(a)
        c0=self.head0(x).squeeze(1);c1=self.head1(a).squeeze(1)+c0;c2=self.head2(z).squeeze(1)+c1
        d4=self.regress(c2);outs=self.refine(d4,ctx[:b],sl[:b],sl[b:],left,right)
        if self.training or return_prob:return {'preds':[F.interpolate(self.regress(c),size=left.shape[-2:],mode='bilinear',align_corners=False)*4 for c in [c0,c1,c2]]+[outs[-1]],'logits':c2,'iter_preds':outs}
        return outs[-1]
