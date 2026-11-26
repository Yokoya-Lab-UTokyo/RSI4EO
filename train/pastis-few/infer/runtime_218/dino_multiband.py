"""Satellite transformer with a trainable patch projection for all ten S2 bands."""
import torch
from torch import nn
from torch.nn import functional as F
from dino_utae import DinoUTAE

class DinoMultiband(DinoUTAE):
    def __init__(self,width=48,train_blocks=12,quality_version=1,**kwargs):
        kwargs.pop('adapter',None)
        super().__init__(width=width,train_blocks=train_blocks,adapter=False,**kwargs)
        self.quality_version=quality_version
        old=self.encoder.embeddings.patch_embeddings
        new=nn.Conv2d(10,old.out_channels,old.kernel_size,old.stride,bias=old.bias is not None)
        with torch.no_grad():
            new.weight.zero_()
            for i,j in enumerate([2,1,0]):new.weight[:,j].copy_(old.weight[:,i])
            if old.bias is not None:new.bias.copy_(old.bias)
        self.encoder.embeddings.patch_embeddings=new;self.encoder.config.num_channels=10
        self.encoder_train_names.update(['encoder.embeddings.patch_embeddings.weight','encoder.embeddings.patch_embeddings.bias'])
        self.register_buffer('mb_mean',torch.tensor([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639],dtype=torch.float32))
        self.register_buffer('mb_std',torch.tensor([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299],dtype=torch.float32))
    def rgb(self,x,dates):
        raw=x[:,:,:10]*self.mb_std[None,None,:,None,None]+self.mb_mean[None,None,:,None,None]
        blue=raw[:,:,0];nir=raw[:,:,6]
        if self.quality_version==2:
            red=raw[:,:,2]
            whiteness=((blue/(red.clamp_min(0)+200)-.5)/.3).clamp(0,1)*torch.sigmoid((nir-3000)/600)
            quality=torch.exp(-torch.relu(blue-900)/750*whiteness)
        else:quality=torch.exp(-torch.relu(blue-700)/600)
        quality=quality*torch.sigmoid((nir-500)/180)*torch.sigmoid((blue+100)/100)
        quality=quality.clamp_min(1e-5)
        dt=(dates[:,None,:]-self.centers[None,:,None]).abs()
        w=(torch.exp(-.5*(dt/12)**2)+.015*torch.exp(-dt/45))[:,:,:,None,None]*quality[:,None]
        comp=torch.einsum('bkthw,btchw->bkchw',w,raw.clamp(-300,9000))/w.sum(2).clamp_min(1e-8)[:,:,None]
        comp=comp.flatten(0,1)
        rgb=(comp[:,:3]/3000).clamp(0,1).pow(.65)
        rgb=(rgb-rgb.new_tensor([.296,.411,.430])[None,:,None,None])/rgb.new_tensor([.143,.156,.213])[None,:,None,None]
        extra=(comp[:,3:]-self.mb_mean[None,3:,None,None])/self.mb_std[None,3:,None,None]
        return F.interpolate(torch.cat([rgb,extra],1),scale_factor=4,mode='bilinear',align_corners=False)
    def optimizer_groups(self):
        groups=[{'params':[],'scale':1.},{'params':[],'scale':.25},{'params':[],'scale':.02},{'params':[],'scale':.2}]
        for name,p in self.named_parameters():
            if not p.requires_grad:continue
            index=3 if name.startswith('encoder.embeddings.patch_embeddings.') else 2 if name.startswith('encoder.') else 1 if name.startswith('core.') else 0
            groups[index]['params'].append(p)
        return groups
