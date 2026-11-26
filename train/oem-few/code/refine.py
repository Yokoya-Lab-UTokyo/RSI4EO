"""Optional image-guided refinement of neural class probabilities."""
import cv2
import numpy as np
import torch


def guided_probabilities(rgb, probabilities, radius=8, eps=.005):
    device=probabilities.device
    image=rgb.permute(1,2,0).float().cpu().numpy()
    p=probabilities.permute(1,2,0).float().cpu().numpy()
    k=2*radius+1
    def box(x): return cv2.boxFilter(x,-1,(k,k),borderType=cv2.BORDER_REFLECT)
    means=box(image)
    rr=box(image[:,:,0]*image[:,:,0])-means[:,:,0]**2+eps
    gg=box(image[:,:,1]*image[:,:,1])-means[:,:,1]**2+eps
    bb=box(image[:,:,2]*image[:,:,2])-means[:,:,2]**2+eps
    rg=box(image[:,:,0]*image[:,:,1])-means[:,:,0]*means[:,:,1]
    rb=box(image[:,:,0]*image[:,:,2])-means[:,:,0]*means[:,:,2]
    gb=box(image[:,:,1]*image[:,:,2])-means[:,:,1]*means[:,:,2]
    c00=gg*bb-gb*gb;c01=rb*gb-rg*bb;c02=rg*gb-rb*gg
    c11=rr*bb-rb*rb;c12=rb*rg-rr*gb;c22=rr*gg-rg*rg
    det=np.maximum(rr*c00+rg*c01+rb*c02,1e-12)
    inv=[[c00/det,c01/det,c02/det],[c01/det,c11/det,c12/det],[c02/det,c12/det,c22/det]]
    mp=box(p)
    cov=[box(image[:,:,i,None]*p)-means[:,:,i,None]*mp for i in range(3)]
    a=[sum(inv[i][j][:,:,None]*cov[j] for j in range(3)) for i in range(3)]
    b=mp-sum(a[i]*means[:,:,i,None] for i in range(3))
    out=box(b)+sum(box(a[i])*image[:,:,i,None] for i in range(3))
    out=np.maximum(out,0)
    out/=np.maximum(out.sum(2,keepdims=True),1e-8)
    return torch.from_numpy(np.ascontiguousarray(out.transpose(2,0,1))).to(device)
