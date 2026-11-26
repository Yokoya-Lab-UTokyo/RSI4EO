import json,random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
cv2.setNumThreads(0)

class Crops(Dataset):
    def __init__(self,meta,crop=512,length=100000,all_data=False,seed=0):
        self.rows=[r for r in json.load(open(meta))['samples'] if all_data or not r['val']]
        self.crop=crop;self.length=length;self.seed=seed;self.cache={}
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
        k=int(rng.integers(4));x=np.rot90(x,k);y=np.rot90(y,k)
        if rng.random()<.5:x=x[:,::-1];y=y[:,::-1]
        x=np.ascontiguousarray(x,dtype=np.float32)/255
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
        np.clip(x,0,1,out=x)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(y).astype(np.int64)),r['event']

class Holdout(Dataset):
    def __init__(self,meta,rank=0,world=1):
        self.rows=[r for r in json.load(open(meta))['samples'] if r['val']][rank::world]
    def __len__(self):return 4*len(self.rows)
    def __getitem__(self,idx):
        r=self.rows[idx//4];top=(idx%4//2)*512;left=(idx%2)*512
        a=np.load('/app/cache/bright/'+r['name']+'.npy',mmap_mode='r')[top:top+512,left:left+512]
        return torch.from_numpy(np.array(a[:,:,:4].transpose(2,0,1),dtype=np.float32)/255),torch.from_numpy(np.array(a[:,:,4],dtype=np.int64)),r['event']
