"""Satellite DINO context on every level of a trainable ResNet feature pyramid."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from det_model import build_detector
class ContextBackbone(nn.Module):
    def __init__(self,backbone,finetune=False,version=3):
        super().__init__();self.local=backbone;self.out_channels=256
        self.version=version;self.patch=16 if version==3 else 14;self.skip=5 if version==3 else 1
        self.dino=AutoModel.from_pretrained('/opt/checkpoints/hf/'+('dinov3-vitl16-pretrain-sat493m' if version==3 else 'dinov2-large'),local_files_only=True,dtype=torch.bfloat16).requires_grad_(False).eval();self.finetune=finetune
        if finetune:
            layers=self.dino.model.layer if version==3 else self.dino.encoder.layer
            for layer in layers[-(24 if finetune=='full' else 6):]:layer.float().requires_grad_(True)
        self.proj=nn.ModuleList([nn.Conv2d(1024,64,1) for _ in range(4)])
        self.fuse=nn.ModuleList([nn.Sequential(nn.Conv2d(512,256,1),nn.GroupNorm(32,256),nn.ReLU(),nn.Conv2d(256,256,3,padding=1)) for _ in range(5)])
        for f in self.fuse:nn.init.zeros_(f[-1].weight);nn.init.zeros_(f[-1].bias)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None]);self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None]);self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
        if version==2:self.sat_mean.copy_(self.mean);self.sat_std.copy_(self.std)
    def train(self,mode=True):super().train(mode);self.dino.eval();return self
    def forward(self,x):
        local=self.local(x)
        inp=(x*self.std+self.mean-self.sat_mean)/self.sat_std
        if self.version==2:inp=F.interpolate(inp,((x.shape[-2]+13)//14*14,(x.shape[-1]+13)//14*14),mode='bilinear',align_corners=False)
        with torch.set_grad_enabled(self.training and bool(self.finetune)):out=self.dino(pixel_values=inp.to(torch.bfloat16),output_hidden_states=True)
        feats=[]
        for p,l in zip(self.proj,[6,12,18,24]):
            f=out.hidden_states[l][:,self.skip:];f=F.layer_norm(f.float(),(f.shape[-1],));f=f.transpose(1,2).reshape(x.shape[0],1024,inp.shape[-2]//self.patch,inp.shape[-1]//self.patch);feats.append(p(f))
        context=torch.cat(feats,1)
        return {k:v+f(torch.cat([v,F.interpolate(context,v.shape[-2:],mode='bilinear',align_corners=False)],1)) for (k,v),f in zip(local.items(),self.fuse)}
def build_dino_detector(pretrained=True,size=800,finetune=False,version=3):
    model=build_detector(pretrained,size,'r50');model.backbone=ContextBackbone(model.backbone,finetune,version);return model
