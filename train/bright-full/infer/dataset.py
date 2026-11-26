import json,random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
cv2.setNumThreads(0)

def coordinate_grid(row,stats,top,left,side,out_size):
    a=np.asarray(row['geo'],dtype=np.float64)
    u=(np.arange(out_size,dtype=np.float64)+.5)*(side/out_size)+left
    v=(np.arange(out_size,dtype=np.float64)+.5)*(side/out_size)+top
    xy=a[0][None,None,:]+u[None,:,None]*(a[1]-a[0])[None,None,:]/1024+v[:,None,None]*(a[2]-a[0])[None,None,:]/1024
    return ((xy-np.asarray(stats[row['name'].rsplit('_',1)[0]]['mean']))/1000).astype(np.float32)

class Crops(Dataset):
    def __init__(self,meta,crop=512,length=100000,all_data=False,seed=0,geo=False,preserve_coverage=False,geo_jitter=.025):
        self.rows=[r for r in json.load(open(meta))['samples'] if all_data or not r['val']]
        self.crop=crop;self.length=length;self.seed=seed;self.cache={}
        self.geo=geo;self.preserve_coverage=preserve_coverage
        self.geo_jitter=geo_jitter
        if geo:self.geo_stats=json.load(open('geo_stats.json'))
        self.pools=[[i for i,r in enumerate(self.rows) if r['counts'][c]>50] for c in range(1,4)]
    def __len__(self):return self.length
    def __getitem__(self,idx):
        rng=np.random.default_rng(self.seed+idx*1009)
        # Half of crops are ordinary tiles, half focus on one of the building classes.
        focus=int(rng.choice([0,1,2,3],p=[.50,.15,.20,.15]))
        i=int(rng.choice(self.pools[focus-1])) if focus and self.pools[focus-1] else int(rng.integers(len(self.rows)))
        r=self.rows[i];n=r['name']
        if n not in self.cache:self.cache[n]=np.load('/app/cache/bright/'+n+'.npy',mmap_mode='r')
        a=self.cache[n];side=self.crop
        if rng.random()<.40:side=int(np.clip(self.crop*rng.uniform(.7,1.4),256,1024))
        coords=r['coords'].get(str(focus),[])
        if focus and coords:
            cy,cx=coords[int(rng.integers(len(coords)))];cy+=int(rng.integers(-side//3,side//3+1));cx+=int(rng.integers(-side//3,side//3+1))
            top=int(np.clip(cy-side//2,0,1024-side));left=int(np.clip(cx-side//2,0,1024-side))
        else:top=int(rng.integers(1025-side));left=int(rng.integers(1025-side))
        a=np.array(a[top:top+side,left:left+side])
        if side!=self.crop:
            x=cv2.resize(a[:,:,:4],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
            y=cv2.resize(a[:,:,4],(self.crop,self.crop),interpolation=cv2.INTER_NEAREST)
        else:x=a[:,:,:4];y=a[:,:,4]
        coords=coordinate_grid(r,self.geo_stats,top,left,side,self.crop) if self.geo else None
        k=int(rng.integers(4));x=np.rot90(x,k);y=np.rot90(y,k)
        if coords is not None:coords=np.rot90(coords,k)
        if rng.random()<.5:
            x=x[:,::-1];y=y[:,::-1]
            if coords is not None:coords=coords[:,::-1]
        x=np.ascontiguousarray(x,dtype=np.float32)/255
        missing_optical=(x[:,:,:3].max(-1)==0) if self.preserve_coverage else None
        if rng.random()<.65:
            rgb=x[:,:,:3]
            contrast=rng.uniform(.8,1.2);brightness=rng.uniform(-.07,.07)
            rgb=(rgb-.4)*contrast+.4+brightness
            rgb*=rng.uniform(.9,1.1,size=(1,1,3))
            if rng.random()<.2:
                gray=rgb.mean(-1,keepdims=True);rgb=gray*.5+rgb*.5
            x[:,:,:3]=rgb
        if rng.random()<.65:
            s=x[:,:,3];s=np.power(s,rng.uniform(.8,1.25))*rng.uniform(.8,1.2)
            if rng.random()<.2:s=cv2.GaussianBlur(s,(3,3),.6)
            x[:,:,3]=s
        if rng.random()<.20:
            dy,dx=rng.integers(-2,3,size=2)
            x[:,:,3]=cv2.warpAffine(x[:,:,3],np.float32([[1,0,dx],[0,1,dy]]),(self.crop,self.crop),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        np.clip(x,0,1,out=x)
        if missing_optical is not None:x[:,:,:3][missing_optical]=0
        if coords is not None:
            coords=coords+rng.normal(0,self.geo_jitter,size=(1,1,2)).astype(np.float32)
            x=np.concatenate([x,coords],axis=-1)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(y).astype(np.int64)),r['event']

class Holdout(Dataset):
    def __init__(self,meta,rank=0,world=1,geo=False):
        self.rows=[r for r in json.load(open(meta))['samples'] if r['val']][rank::world]
        self.geo=geo
        if geo:self.geo_stats=json.load(open('geo_stats.json'))
    def __len__(self):return 4*len(self.rows)
    def __getitem__(self,idx):
        r=self.rows[idx//4];top=(idx%4//2)*512;left=(idx%2)*512
        a=np.load('/app/cache/bright/'+r['name']+'.npy',mmap_mode='r')[top:top+512,left:left+512]
        x=np.array(a[:,:,:4],dtype=np.float32)/255
        if self.geo:x=np.concatenate([x,coordinate_grid(r,self.geo_stats,top,left,512,512)],axis=-1)
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy(np.array(a[:,:,4],dtype=np.int64)),r['event']
