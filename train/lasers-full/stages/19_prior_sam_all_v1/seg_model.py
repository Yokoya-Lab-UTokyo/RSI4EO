import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from torchvision.models import resnet18
DINO='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'

class Conv(nn.Sequential):
 def __init__(self, a,b,k=3):
  super().__init__(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.GroupNorm(min(32,b),b),nn.GELU())
class Residual(nn.Module):
 def __init__(self,c):
  super().__init__(); self.block=nn.Sequential(Conv(c,c),nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(32,c))
 def forward(self,x):return F.gelu(x+self.block(x))
class Segmenter(nn.Module):
 def __init__(self,nclass=122,pretrained=True,width=128,highres=False,backbone='dinov3'):
  super().__init__()
  self.backbone=backbone;path=DINO if backbone=='dinov3' else '/opt/checkpoints/hf/dinov2-large'
  if pretrained:self.encoder=AutoModel.from_pretrained(path,attn_implementation='sdpa')
  else:
   from transformers import AutoConfig
   self.encoder=AutoModel.from_config(AutoConfig.from_pretrained(path),attn_implementation='sdpa')
  self.encoder.embeddings.mask_token.requires_grad_(False)
  for param in (self.encoder.norm if backbone=='dinov3' else self.encoder.layernorm).parameters():param.requires_grad_(False)
  self.proj=nn.ModuleList([Conv(1024,width,1) for _ in range(4)])
  self.fuse=nn.ModuleList([nn.Sequential(Residual(width),Conv(width,width)) for _ in range(4)])
  rn=resnet18(weights='IMAGENET1K_V1' if pretrained else None)
  self.detail=nn.Sequential(rn.conv1,rn.bn1,rn.relu,rn.maxpool,rn.layer1)
  self.head=nn.Sequential(Conv(width+64,width),Residual(width),nn.Dropout2d(.1),nn.Conv2d(width,nclass,1))
  self.highres=highres
  if highres:
   self.refine=nn.Sequential(Conv(width+64,64),Residual(64),nn.Conv2d(64,nclass,1))
   torch.nn.init.zeros_(self.refine[-1].weight);torch.nn.init.zeros_(self.refine[-1].bias)
  self.register_buffer('mean',torch.tensor([.430,.411,.296] if backbone=='dinov3' else [.485,.456,.406]).view(1,3,1,1))
  self.register_buffer('std',torch.tensor([.213,.156,.143] if backbone=='dinov3' else [.229,.224,.225]).view(1,3,1,1))
  self.register_buffer('immean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
  self.register_buffer('imstd',torch.tensor([.229,.224,.225]).view(1,3,1,1))
 def forward(self,x,return_features=False):
  h,w=x.shape[-2:];patch=16 if self.backbone=='dinov3' else 14;hh,ww=h//patch,w//patch
  enc=self.encoder(pixel_values=(x-self.mean)/self.std,output_hidden_states=True)
  fs=[]
  for i,idx in enumerate([6,12,18,24]):
   t=enc.hidden_states[idx][:,5 if self.backbone=='dinov3' else 1:,:]
   t=F.layer_norm(t,(1024,)).transpose(1,2).reshape(x.shape[0],1024,hh,ww)
   t=self.proj[i](t)
   fs.append(F.interpolate(t,size=(h//4//(2**i),w//4//(2**i)),mode='bilinear',align_corners=False))
  y=self.fuse[3](fs[3])
  for i in [2,1,0]:y=self.fuse[i](fs[i]+F.interpolate(y,size=fs[i].shape[-2:],mode='bilinear',align_corners=False))
  stem=self.detail[:3]((x-self.immean)/self.imstd)
  d=self.detail[3:](stem)
  logits=self.head(torch.cat([y,d],dim=1))
  if self.highres:
   up=F.interpolate(y,size=stem.shape[-2:],mode='bilinear',align_corners=False)
   logits=F.interpolate(logits,size=stem.shape[-2:],mode='bilinear',align_corners=False)+self.refine(torch.cat([up,stem],1))
  return (logits,y,stem) if return_features else logits
