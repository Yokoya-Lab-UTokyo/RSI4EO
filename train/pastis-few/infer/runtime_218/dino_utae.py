"""A trained satellite-image correction for a temporal-attention segmentation model."""
import torch
from torch import nn
from torch.nn import functional as F
from utae import UTAE
from seasonal import Block,conv

class DinoUTAE(nn.Module):
    def __init__(self,width=48,train_blocks=4,adapter=False,core_config=None,**kwargs):
        super().__init__()
        from transformers import AutoModel
        if core_config:
            from networks import build_model
            self.core=build_model(core_config)
        else:self.core=UTAE(width=width)
        self.encoder=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True)
        self.encoder_train_names=set()
        for name,p in self.encoder.named_parameters():
            train=name.startswith(tuple(f'model.layer.{i}.' for i in range(24-train_blocks,24))) or name.startswith('norm.')
            p.requires_grad_(train)
            if train:self.encoder_train_names.add('encoder.'+name)
        self.project=nn.Sequential(nn.Conv2d(1024,32,1,bias=False),nn.GroupNorm(8,32),nn.GELU())
        self.fuse=nn.Sequential(conv(192+width,128,1),Block(128,64),nn.Dropout2d(.15))
        self.refine=nn.Sequential(conv(64+width,64),nn.Conv2d(64,19,1))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('centers',torch.tensor([34.,169.,214.,259.,304.,364.]))
        self.spectral_adapter=None
        if adapter:
            self.spectral_adapter=nn.Conv2d(10,3,1)
            nn.init.zeros_(self.spectral_adapter.weight);nn.init.zeros_(self.spectral_adapter.bias)
            with torch.no_grad():
                for i,j in enumerate([2,1,0]):self.spectral_adapter.weight[i,j]=1.
            self.register_buffer('band_mean',torch.tensor([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639],dtype=torch.float32))
            self.register_buffer('band_std',torch.tensor([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299],dtype=torch.float32))
    def rgb(self,x,dates):
        blue=x[:,:,0]*1943+1166;green=x[:,:,1]*1882+1376;red=x[:,:,2]*1959+1429;nir=x[:,:,6]*1785+3206
        quality=torch.exp(-torch.relu(blue-700)/600)*torch.sigmoid((nir-500)/180)*torch.sigmoid((blue+100)/100)
        quality=quality.clamp_min(1e-5)
        dt=(dates[:,None,:]-self.centers[None,:,None]).abs()
        w=(torch.exp(-.5*(dt/12)**2)+.015*torch.exp(-dt/45))[:,:,:,None,None]*quality[:,None]
        colors=torch.stack([red,green,blue],2) if self.spectral_adapter is None else x[:,:,:10]*self.band_std[None,None,:,None,None]+self.band_mean[None,None,:,None,None]
        colors=colors.clamp(-300,9000)
        rgb=torch.einsum('bkthw,btchw->bkchw',w,colors)/w.sum(2).clamp_min(1e-8)[:,:,None]
        rgb=rgb.flatten(0,1)/3000.
        if self.spectral_adapter is not None:rgb=self.spectral_adapter(rgb)
        rgb=rgb.clamp(1e-4 if self.spectral_adapter is not None else 0.,1).pow(.65)
        rgb=F.interpolate(rgb,scale_factor=4,mode='bilinear',align_corners=False)
        return (rgb-rgb.new_tensor([.430,.411,.296])[None,:,None,None])/rgb.new_tensor([.213,.156,.143])[None,:,None,None]
    def forward(self,x,dates):
        logits,feat=self.core(x,dates,return_features=True)
        b,t,c,h,w=x.shape
        rgb=self.rgb(x,dates)
        token=self.encoder(pixel_values=rgb).last_hidden_state[:,5:]
        token=F.layer_norm(token.float(),(1024,)).transpose(1,2).reshape(b*6,1024,h//4,w//4)
        d=self.project(token).view(b,192,h//4,w//4)
        z=self.fuse(torch.cat([d,F.interpolate(feat,size=d.shape[-2:],mode='bilinear',align_corners=False)],1))
        z=F.interpolate(z,size=(h,w),mode='bilinear',align_corners=False)
        correction=self.refine(torch.cat([z,feat],1))
        return logits+correction
    def optimizer_groups(self):
        groups=[{'params':[],'scale':1.},{'params':[],'scale':.25},{'params':[],'scale':.02}]
        for name,p in self.named_parameters():
            if not p.requires_grad:continue
            group=2 if name.startswith('encoder.') else 1 if name.startswith('core.') else 0
            groups[group]['params'].append(p)
        return groups
    def trained_state_dict(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('encoder.') or k in self.encoder_train_names}
