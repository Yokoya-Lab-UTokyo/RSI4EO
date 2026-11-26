"""Conservative spatial smoothing of neural-network class probabilities."""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.segmentation import slic

def smooth_probabilities(prob,season,segments=100,compactness=.4,mix=.25):
    feat=season[::2][:,[1,2,6,8]].reshape(-1,128,128).transpose(1,2,0)
    feat=gaussian_filter(feat.astype(np.float32),sigma=(.5,.5,0))
    regions=slic(feat,n_segments=segments,compactness=compactness,convert2lab=False,start_label=0,channel_axis=-1,enforce_connectivity=True)
    count=np.bincount(regions.ravel());n=len(count)
    avg=np.stack([np.bincount(regions.ravel(),weights=p.ravel(),minlength=n)/count for p in prob])
    return (1-mix)*prob+mix*avg[:,regions]

def bilateral_probabilities(prob,season,kernel=15,sigma=.08,mix=.25,iterations=3):
    import torch
    import torch.nn.functional as F
    h,w=prob.shape[-2:]
    feat=season[:,::2][:,:,[2,6,8]].flatten(1,2).float()
    def neighbors(x):
        return F.unfold(F.pad(x,(kernel//2,)*4,mode='reflect'),kernel).reshape(x.shape[0],x.shape[1],kernel*kernel,h,w)
    distance=(neighbors(feat)-feat[:,:,None]).square().mean(1)
    offset=torch.arange(kernel,device=prob.device)-kernel//2
    spatial=(offset[:,None].square()+offset[None,:].square()).flatten()/(2*(kernel/3)**2)
    weights=torch.exp(-distance/(2*sigma*sigma)-spatial[None,:,None,None])
    weights/=weights.sum(1,keepdim=True)
    smoothed=prob
    for _ in range(iterations):smoothed=(neighbors(smoothed)*weights[:,None]).sum(2)
    if isinstance(mix,(list,tuple,np.ndarray)):
        mix=torch.as_tensor(mix,device=prob.device,dtype=prob.dtype)[None,:,None,None]
    return prob*(1-mix)+smoothed*mix

def meanfield_probabilities(prob,season,kernel=15,sigma=.08,strength=2.,iterations=3):
    """Keep neural unary probabilities while encouraging nearby spectral agreement."""
    import torch
    import torch.nn.functional as F
    h,w=prob.shape[-2:]
    def neighbors(x):
        return F.unfold(F.pad(x,(kernel//2,)*4,mode='reflect'),kernel).reshape(x.shape[0],x.shape[1],kernel*kernel,h,w)
    feat=season[:,::2][:,:,[2,6,8]].flatten(1,2).float()
    distance=(neighbors(feat)-feat[:,:,None]).square().mean(1)
    offset=torch.arange(kernel,device=prob.device)-kernel//2
    spatial=(offset[:,None].square()+offset[None,:].square()).flatten()/(2*(kernel/3)**2)
    affinity=torch.exp(-distance/(2*sigma*sigma)-spatial[None,:,None,None])
    affinity[:,kernel*kernel//2]=0
    affinity/=affinity.sum(1,keepdim=True).clamp_min(1e-8)
    unary=prob.float().clamp_min(1e-8)
    unary=(unary/unary.sum(1,keepdim=True)).log()
    q=unary.softmax(1)
    for _ in range(iterations):
        q=(unary+strength*(neighbors(q)*affinity[:,None]).sum(2)).softmax(1)
    return q
