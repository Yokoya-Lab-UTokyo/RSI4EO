import torch
from torch import nn
from seg_model import ShipUNet

def contrast_channel(crop):
    import numpy as np
    margin=max(1,min(crop.shape)//6)
    background=np.concatenate([crop[:margin].ravel(),crop[-margin:].ravel(),crop[margin:-margin,:margin].ravel(),crop[margin:-margin,-margin:].ravel()])
    median=float(np.median(background));sigma=max(.04,float(np.median(np.abs(background-median)))*1.4826)
    return np.clip(.25+(crop-median)/(4*sigma),0,1).astype(np.float32)

class ResidualRefiner(ShipUNet):
    def __init__(self,pretrained=True,arch="r18"):
        super().__init__(pretrained,arch)
        self.quality=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(2048 if arch=='r50' else 512,128),nn.ReLU(),nn.Linear(128,1))
        self._feature=None
        self.enc.layer4.register_forward_hook(self._capture)
    def _capture(self,module,inputs,output):self._feature=output
    def forward(self,x):
        mask=super().forward(x)[:,:1]
        quality=self.quality(self._feature)
        self._feature=None
        return mask,quality

class DinoRefiner(ShipUNet):
    def __init__(self,pretrained=True,finetune=False,version=3):
        super().__init__(pretrained,'r34')
        from transformers import AutoModel
        self.version=version;self.patch=16 if version==3 else 14;self.skip=5 if version==3 else 1
        self.dino=AutoModel.from_pretrained('/opt/checkpoints/hf/'+('dinov3-vitl16-pretrain-sat493m' if version==3 else 'dinov2-large'),local_files_only=True,dtype=torch.bfloat16)
        self.dino.requires_grad_(False).eval();self.finetune=finetune
        if finetune:
            layers=self.dino.model.layer if version==3 else self.dino.encoder.layer
            for layer in layers[18:]:layer.float().requires_grad_(True)
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(1024,64,1,bias=False),nn.GroupNorm(8,64),nn.GELU()) for _ in range(4)])
        self.fusion=nn.Conv2d(256,256,1)
        nn.init.zeros_(self.fusion.weight);nn.init.zeros_(self.fusion.bias)
        self.quality=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,128),nn.ReLU(),nn.Linear(128,1))
        self.dino_quality=nn.Sequential(nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.dino_quality[-1].weight);nn.init.zeros_(self.dino_quality[-1].bias)
        self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None]);self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
        if version==2:self.sat_mean.copy_(self.mean);self.sat_std.copy_(self.std)
    def train(self,mode=True):
        super().train(mode);self.dino.eval();return self
    def forward(self,x):
        from torch.nn import functional as F
        raw=self.raw(x);xn=(x-self.mean)/self.std;e=self.enc
        x0=e.relu(e.bn1(e.conv1(xn)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        inp=(x[:,:1].expand(-1,3,-1,-1)-self.sat_mean)/self.sat_std
        if self.version==2:inp=F.interpolate(inp,((x.shape[-2]+13)//14*14,(x.shape[-1]+13)//14*14),mode='bilinear',align_corners=False)
        with torch.set_grad_enabled(self.training and self.finetune):
            out=self.dino(pixel_values=inp.to(torch.bfloat16),output_hidden_states=True)
        hh=inp.shape[-2]//self.patch;ww=inp.shape[-1]//self.patch;feats=[]
        for proj,layer in zip(self.proj,[6,12,18,24]):
            feat=out.hidden_states[layer][:,self.skip:].float();feat=F.layer_norm(feat,(feat.shape[-1],));feats.append(proj(feat.transpose(1,2).reshape(x.shape[0],1024,hh,ww)))
        context=self.fusion(torch.cat(feats,1))
        if context.shape[-2:]!=x3.shape[-2:]:context=F.interpolate(context,x3.shape[-2:],mode='bilinear',align_corners=False)
        x3=x3+context
        mask=self.head(self.up0(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0),raw))[:,:1]
        return mask,self.quality(x4)+self.dino_quality(feat.mean(1))
    def load_state_dict(self,state_dict,strict=True,assign=False):
        # Frozen encoder tensors are provided by the permitted local checkpoint.
        return super().load_state_dict(state_dict,strict=False,assign=assign)

def Refiner(pretrained=True,arch='r18'):
    return DinoRefiner(pretrained,arch.endswith('_ft'),2 if arch.startswith('dino2') else 3) if arch in ('dino','dino_ft','dino2','dino2_ft') else ResidualRefiner(pretrained,arch)
