"""Signed-disparity stereo network: pretrained image pyramid, learned cost aggregation,
local correspondence refinement and convex upsampling. All final disparities are neural predictions.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34


def conv2(a,b,k=3,s=1,d=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,padding=(k//2)*d,dilation=d,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))

def conv3(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv3d(a,b,k,s,k//2,bias=False),nn.BatchNorm3d(b),nn.ReLU(inplace=True))

class Res2(nn.Module):
    def __init__(self,c,d=1):
        super().__init__(); self.a=conv2(c,c,d=d); self.b=nn.Sequential(nn.Conv2d(c,c,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):return F.relu(x+self.b(self.a(x)),inplace=True)

class Feature(nn.Module):
    def __init__(self,backbone='resnet18',pretrained=True):
        super().__init__()
        net=(resnet34 if backbone=='resnet34' else resnet18)(weights=None)
        if pretrained:
            path='/opt/checkpoints/torch/hub/checkpoints/'+('resnet34-b627a593.pth' if backbone=='resnet34' else 'resnet18-f37072fd.pth')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.stem=nn.Sequential(net.conv1,net.bn1,net.relu)
        self.pool=net.maxpool
        self.layer1,self.layer2,self.layer3,self.layer4=net.layer1,net.layer2,net.layer3,net.layer4
        self.lateral=nn.ModuleList([conv2(c,32,1) for c in (64,128,256,512)])
        self.smooth=nn.ModuleList([conv2(32,32) for _ in range(3)])
        self.shallow=nn.Sequential(conv2(1,32,3,2),conv2(32,32),Res2(32))
        self.local4=nn.Sequential(conv2(32,32,3,2),Res2(32),Res2(32))
        self.out=nn.Sequential(conv2(64,64),Res2(64),nn.Conv2d(64,64,1,bias=False))
        self.cat=nn.Sequential(conv2(64,32),nn.Conv2d(32,8,1,bias=False))
        self.ctx=nn.Sequential(conv2(64,32),Res2(32))
    def forward(self,x):
        # z-scored panchromatic intensities are shared by both image branches.
        s=self.shallow(x)
        a=self.layer1(self.pool(self.stem(x.repeat(1,3,1,1))))
        b=self.layer2(a);c=self.layer3(b);d=self.layer4(c)
        fs=[f(t) for f,t in zip(self.lateral,[a,b,c,d])]
        p=fs[-1]
        for i in (2,1,0):p=self.smooth[i](fs[i]+F.interpolate(p,size=fs[i].shape[-2:],mode='bilinear',align_corners=False))
        desc=self.out(torch.cat([p,self.local4(s)],1))
        return desc,self.cat(desc),self.ctx(desc),s

def build_volume(l,r,lc,rc,dmin=-32,dmax=16):
    b,c,h,w=l.shape;g=8
    ls=l.reshape(b,g,c//g,h,w)
    vols=[]
    for d in range(dmin,dmax):
        if d>0:
            corr=(ls[...,d:]*r[...,:-d].reshape(b,g,c//g,h,w-d)).mean(2)
            cc=torch.cat([lc[...,d:],rc[...,:-d]],1)
            v=F.pad(torch.cat([corr,cc],1),(d,0))
        elif d<0:
            corr=(ls[...,:d]*r[...,-d:].reshape(b,g,c//g,h,w+d)).mean(2)
            cc=torch.cat([lc[...,:d],rc[...,-d:]],1)
            v=F.pad(torch.cat([corr,cc],1),(0,-d))
        else:v=torch.cat([(ls*r.reshape(b,g,c//g,h,w)).mean(2),lc,rc],1)
        vols.append(v)
    return torch.stack(vols,2).contiguous()

class Hourglass(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.down1=nn.Sequential(conv3(c,c*2,s=2),conv3(c*2,c*2))
        self.down2=nn.Sequential(conv3(c*2,c*4,s=2),conv3(c*4,c*4))
        self.down3=nn.Sequential(conv3(c*4,c*4,s=2),conv3(c*4,c*4))
        self.up3=nn.Sequential(nn.ConvTranspose3d(c*4,c*4,4,2,1,bias=False),nn.BatchNorm3d(c*4))
        self.up2=nn.Sequential(nn.ConvTranspose3d(c*4,c*2,4,2,1,bias=False),nn.BatchNorm3d(c*2))
        self.up1=nn.Sequential(nn.ConvTranspose3d(c*2,c,4,2,1,bias=False),nn.BatchNorm3d(c))
        self.skip2=conv3(c*4,c*4,1);self.skip1=conv3(c*2,c*2,1);self.skip0=conv3(c,c,1)
    def forward(self,x):
        a=self.down1(x);b=self.down2(a);c=self.down3(b)
        c=F.relu(self.up3(c)+self.skip2(b),inplace=True)
        c=F.relu(self.up2(c)+self.skip1(a),inplace=True)
        return F.relu(self.up1(c)+self.skip0(x),inplace=True)

def warp(x,d):
    # Full floating-point coordinates avoid bf16 quantization of disparity/locations.
    b,c,h,w=x.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=x.device,dtype=torch.float32),torch.arange(w,device=x.device,dtype=torch.float32),indexing='ij')
    gx=2*(xx[None]-d[:,0].float())/max(w-1,1)-1
    gy=(2*yy/max(h-1,1)-1)[None].expand(b,-1,-1)
    return F.grid_sample(x.float(),torch.stack([gx,gy],-1),align_corners=True,padding_mode='border')

class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        # Work at half resolution with local matching descriptors and photometric error.
        self.proj=nn.Conv2d(32,16,1)
        self.inp=conv2(32+32+9+4,64)
        self.blocks=nn.Sequential(Res2(64),Res2(64,2),Res2(64,4),Res2(64,8),Res2(64))
        self.delta=nn.Sequential(conv2(64,32),nn.Conv2d(32,1,3,padding=1))
        self.mask=nn.Sequential(conv2(64,32),nn.Conv2d(32,9*4,1))
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
    def forward(self,d4,ctx,sl,sr,left,right):
        size=sl.shape[-2:]
        d=F.interpolate(d4.float(),size=size,mode='bilinear',align_corners=False)*2
        ctx=F.interpolate(ctx,size=size,mode='bilinear',align_corners=False)
        fl=F.normalize(self.proj(sl).float(),dim=1);fr=F.normalize(self.proj(sr).float(),dim=1)
        corrs=[]
        for off in range(-4,5):corrs.append((fl*warp(fr,d+off)).sum(1,keepdim=True))
        li=F.interpolate(left.float(),size=size,mode='bilinear',align_corners=False)
        ri=F.interpolate(right.float(),size=size,mode='bilinear',align_corners=False)
        wr=warp(ri,d)
        x=self.blocks(self.inp(torch.cat([sl,ctx,*corrs,d/32,li,wr,li-wr],1)))
        d=d+self.delta(x).float()
        mask=self.mask(x).float().reshape(d.shape[0],1,9,2,2,*size).softmax(2)
        vals=F.unfold(d*2,[3,3],padding=1).reshape(d.shape[0],1,9,1,1,*size)
        out=(mask*vals).sum(2).permute(0,1,4,2,5,3).reshape(d.shape[0],1,size[0]*2,size[1]*2)
        return out

class Stereo(nn.Module):
    def __init__(self,backbone='resnet18',channels=16,pretrained=True,refine=True):
        super().__init__();self.config=dict(backbone=backbone,channels=channels,refine=refine)
        self.dmin,self.dmax=-32,16;self.base_min,self.base_max=-32,16
        self.features=Feature(backbone,pretrained)
        c=channels
        self.stem=nn.Sequential(conv3(24,c),conv3(c,c))
        self.res=nn.Sequential(conv3(c,c),nn.Conv3d(c,c,3,padding=1,bias=False),nn.BatchNorm3d(c))
        self.hg1=Hourglass(c);self.hg2=Hourglass(c)
        self.head0=nn.Sequential(conv3(c,c),nn.Conv3d(c,1,3,padding=1))
        self.head1=nn.Sequential(conv3(c,c),nn.Conv3d(c,1,3,padding=1))
        self.head2=nn.Sequential(conv3(c,c),nn.Conv3d(c,1,3,padding=1))
        self.refine=Refine() if refine else None
        self.register_buffer('candidates',torch.arange(-32,16,dtype=torch.float32).reshape(1,48,1,1),persistent=False)
    def set_disparity_scale(self,scale):
        self.dmin=math.floor(self.base_min*scale/8)*8;self.dmax=math.ceil(self.base_max*scale/8)*8
        self.candidates=torch.arange(self.dmin,self.dmax,device=self.candidates.device,dtype=torch.float32).reshape(1,-1,1,1)
    def regress(self,cost):
        logits=cost.float();temp=getattr(self,'temperature',1.)
        if temp!=1.:logits=logits/temp
        prob=logits.softmax(1);radius=getattr(self,'regression_radius',0)
        if radius:
            mode=prob.argmax(1,keepdim=True);idx=torch.arange(prob.shape[1],device=prob.device).view(1,-1,1,1)
            prob=prob*((idx-mode).abs()<=radius);prob=prob/prob.sum(1,keepdim=True).clamp_min(1e-8)
        return (prob*self.candidates).sum(1,keepdim=True)
    def forward(self,left,right,return_prob=False):
        b=left.shape[0];f,fc,ctx,sl=self.features(torch.cat([left,right],0))
        l,r=f[:b],f[b:];lc,rc=fc[:b],fc[b:]
        vol=build_volume(l,r,lc,rc,self.dmin,self.dmax)
        x=self.stem(vol);x=F.relu(x+self.res(x),inplace=True)
        a=self.hg1(x);z=self.hg2(a)
        c0=self.head0(x).squeeze(1);c1=self.head1(a).squeeze(1)+c0;c2=self.head2(z).squeeze(1)+c1
        d4=self.regress(c2)
        final=self.refine(d4,ctx[:b],sl[:b],sl[b:],left,right) if self.refine is not None else F.interpolate(d4,size=left.shape[-2:],mode='bilinear',align_corners=False)*4
        if self.training or return_prob:
            preds=[F.interpolate(self.regress(c),size=left.shape[-2:],mode='bilinear',align_corners=False)*4 for c in [c0,c1,c2]]+[final]
            return {'preds':preds,'logits':c2}
        return final
