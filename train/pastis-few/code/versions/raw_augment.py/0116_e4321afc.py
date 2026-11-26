"""Radiometrically consistent multispectral augmentation."""
import torch

def physical_augment(x,strength):
    mean=x.new_tensor([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639])[None,None,:,None,None]
    std=x.new_tensor([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299])[None,None,:,None,None]
    raw=x[:,:,:10]*std+mean
    common=torch.randn(len(x),1,1,1,1,device=x.device)*strength*.8
    gain=(common+torch.randn(len(x),1,10,1,1,device=x.device)*strength*.5).exp()
    bias=torch.randn(len(x),1,10,1,1,device=x.device)*strength*.18*std
    raw=(raw*gain+bias).clamp(-1000,15000)
    red,green,nir,re,swir=[raw[:,:,i] for i in [2,1,6,4,8]]
    ratio=lambda a,b:((a-b)/((a+b).clamp_min(200)+200)).clamp(-1,1)
    vi=torch.stack([ratio(nir,red),ratio(nir,swir),ratio(nir,re),ratio(green,swir)],2)*2
    return torch.cat([(raw-mean)/std,vi],2)
