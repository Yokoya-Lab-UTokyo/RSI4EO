"""Optional spectral edge-aware averaging of neural probabilities."""
import numpy as np
import torch
from torch.nn import functional as F

def diffuse(prob,feat,steps=15,strength=.7,sigma=.18):
    x=feat.float()
    # Neighbor affinity uses the whole clear-sky season, preserving parcel edges.
    dh=((x[:,:,:,1:]-x[:,:,:,:-1])**2).mean(1,keepdim=True)
    dv=((x[:,:,1:,:]-x[:,:,:-1,:])**2).mean(1,keepdim=True)
    wh=torch.exp(-dh/(2*sigma*sigma));wv=torch.exp(-dv/(2*sigma*sigma))
    base=prob.float();p=base
    den=F.pad(wh,(0,1))+F.pad(wh,(1,0))+F.pad(wv,(0,0,0,1))+F.pad(wv,(0,0,1,0))
    for _ in range(steps):
        z=F.pad(p[:,:,:,1:]*wh,(0,1))+F.pad(p[:,:,:,:-1]*wh,(1,0))
        z=z+F.pad(p[:,:,1:,:]*wv,(0,0,0,1))+F.pad(p[:,:,:-1,:]*wv,(0,0,1,0))
        p=(1-strength)*base+strength*z/den.clamp_min(1e-6)
    return p

def superpixel(prob,feat,n_segments=300,blend=.7,compactness=.3):
    from skimage.segmentation import slic
    x=feat[0].float().cpu().numpy()
    # A small spectral basis is sufficient to locate the spatial boundaries.
    x=x.reshape(27,14,128,128)[[1,7,10,13,16,19,22,25]][:,[2,6,8,10]].reshape(-1,128,128)
    x=np.moveaxis(x,0,-1)
    segments=slic(x,n_segments=n_segments,compactness=compactness,start_label=0,convert2lab=False,sigma=.5,channel_axis=-1)
    labels=torch.from_numpy(segments.ravel()).long().to(prob.device)
    n=int(labels.max())+1
    p=prob[0].reshape(19,-1)
    avg=torch.zeros(19,n,device=prob.device)
    avg.scatter_add_(1,labels[None].expand(19,-1),p)
    count=torch.bincount(labels,minlength=n).float().clamp_min(1)
    avg=avg/count[None]
    return prob*(1-blend)+avg[:,labels].reshape_as(prob)*blend
