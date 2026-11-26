"""Keep dense training crops on the full-image SAR normalization used at inference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from advanced_data import LabeledCrops

def sar_histograms(images,cache=None):
    if cache and Path(cache).exists():return np.load(cache)
    def one(i):
        return np.bincount(images[i,:,:,3].ravel(),minlength=256).astype('float64')/images.shape[1]/images.shape[2]
    with ThreadPoolExecutor(8) as pool:result=np.stack(list(pool.map(one,range(len(images)))))
    if cache:
        temporary=str(cache)+'.tmp.npy';np.save(temporary,result);Path(temporary).replace(cache)
    return result

def transformed_stats(hist,gamma=1.,gain=1.,offset=0.):
    values=((np.arange(256,dtype=np.float64)/255)**gamma*gain+offset).clip(0,1)
    mean=float(hist@values);std=float(np.sqrt(max(0.,hist@(values*values)-mean*mean)))
    return mean,max(std,.06)

def attach_stats(x,stats):
    channels=np.broadcast_to(np.array(stats,dtype=np.float32)[:,None,None],(2,*x.shape[:2]))
    return torch.from_numpy(np.concatenate([np.ascontiguousarray(x.transpose(2,0,1)),channels],0))

class GlobalStatsLabeled(LabeledCrops):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.hist=sar_histograms(np.stack([x for x,y in self.samples]))

    def __getitem__(self,index):
        rng=np.random.default_rng(self.seed*10000000+index)
        idx=int(rng.integers(len(self.samples)));x,y=self.samples[idx];h,w=y.shape
        scale=float(np.exp(rng.uniform(np.log(.65),np.log(1.7))))
        size=min(int(round(self.crop*scale)),h,w)
        if rng.random()<.35:
            points=self.coords[idx][int(rng.integers(3))]
            if len(points):
                cy,cx=points[int(rng.integers(len(points)))]
                top=int(np.clip(cy-rng.integers(size),0,h-size));left=int(np.clip(cx-rng.integers(size),0,w-size))
            else:top,left=int(rng.integers(h-size+1)),int(rng.integers(w-size+1))
        else:top,left=int(rng.integers(h-size+1)),int(rng.integers(w-size+1))
        x=cv2.resize(x[top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
        y=cv2.resize(y[top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_NEAREST)
        k=int(rng.integers(4));x,y=np.rot90(x,k),np.rot90(y,k)
        if rng.random()<.5:x,y=x[:,::-1],y[:,::-1]
        x=x.astype(np.float32)/255
        if rng.random()<.85:
            optical=x[:,:,:3]
            optical=optical*rng.uniform(.8,1.2)+rng.uniform(-.08,.08)
            optical=(optical-optical.mean((0,1),keepdims=True))*rng.uniform(.8,1.2)+optical.mean((0,1),keepdims=True)
            optical=optical*rng.uniform(.88,1.12,(1,1,3))
            if rng.random()<.25:optical=.65*optical+.35*optical.mean(-1,keepdims=True)
            x[:,:,:3]=np.clip(optical,0,1)
        gamma,gain,offset=1.,1.,0.
        if rng.random()<.85:
            gamma,gain,offset=rng.uniform(.8,1.2),rng.uniform(.85,1.15),rng.uniform(-.035,.035)
            x[:,:,3]=(np.maximum(x[:,:,3],0)**gamma*gain+offset).clip(0,1)
        if rng.random()<.12:x[:,:,:3]=cv2.GaussianBlur(x[:,:,:3],(3,3),rng.uniform(.1,.8))
        return attach_stats(x,transformed_stats(self.hist[idx],gamma,gain,offset)),torch.from_numpy(np.ascontiguousarray(y).astype(np.int64)),self.events[idx]

def install_global_sar_hook(model):
    model.sar.training_global_stats=None
    def adjust(module,args):
        if not module.training or module.training_global_stats is None:return
        normalized=args[0];stats=module.training_global_stats
        if len(stats)!=len(normalized):raise RuntimeError('SAR statistics batch mismatch')
        amplitude=normalized[:,:1]*model.std[:,:1]+model.mean[:,:1]
        contrast=((amplitude-stats[:,0:1])/stats[:,1:2].clamp_min(.06)*.2+.45).clamp(0,1)
        contrast=(contrast-model.mean[:,1:2])/model.std[:,1:2]
        return (torch.cat([normalized[:,:1],contrast,normalized[:,2:]],1),)
    return model.sar.register_forward_pre_hook(adjust)
