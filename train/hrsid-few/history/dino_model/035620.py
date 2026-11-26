"""Frozen satellite DINOv3 features fused into a trainable ResNet U-Net."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from seg_model import ShipUNet, Block

class DinoShipUNet(ShipUNet):
    def __init__(self,pretrained=True,finetune=False):
        super().__init__(pretrained,'r34')
        self.dino=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True,dtype=torch.bfloat16)
        self.dino.requires_grad_(False).eval();self.finetune=finetune
        if finetune:
            for layer in self.dino.model.layer[18:]:layer.float().requires_grad_(True)
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(1024,64,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True)) for _ in range(4)])
        self.fuse=Block(512,256)
        self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None]);self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
    def train(self,mode=True):
        super().train(mode);self.dino.eval();return self
    def forward(self,x):
        raw=self.raw(x);xnorm=(x-self.mean)/self.std;e=self.enc
        x0=e.relu(e.bn1(e.conv1(xnorm)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        with torch.set_grad_enabled(self.training and self.finetune):
            out=self.dino(pixel_values=((x-self.sat_mean)/self.sat_std).to(torch.bfloat16),output_hidden_states=True)
        hh=x.shape[-2]//16;ww=x.shape[-1]//16
        feats=[]
        for proj,layer in zip(self.proj,[6,12,18,24]):
            f=out.hidden_states[layer][:,5:];f=F.layer_norm(f.float(),(f.shape[-1],));f=f.transpose(1,2).reshape(x.shape[0],1024,hh,ww);feats.append(proj(f))
        x3=self.fuse(torch.cat([x3,*feats],1))
        return self.head(self.up0(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0),raw))

def build_seg(pretrained=True,arch='r34'):
    return DinoShipUNet(pretrained,arch=='dino_ft') if arch in ('dino','dino_ft') else ShipUNet(pretrained,arch)

def compact_state(model):
    trainable={k for k,p in model.named_parameters() if p.requires_grad}
    return {k:v for k,v in model.state_dict().items() if not k.startswith('dino.') or k in trainable}
