from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from advanced_model import EVENTS

cv2.setNumThreads(0)

def read_sample(root,name,labels=True):
    root=Path(root)
    pre=np.array(Image.open(root/'pre'/f'{name}.tif'))[:,:,:3]
    post=np.array(Image.open(root/'post'/f'{name}.tif'))
    if post.ndim==3: post=post[:,:,0]
    x=np.concatenate([pre,post[:,:,None]],-1)
    y=np.array(Image.open(root/'labels'/f'{name}.tif')) if labels else None
    return x,y


class LabeledCrops(Dataset):
    def __init__(self,root='/app/data/train',crop=384,length=10000,holdout=False,seed=1,damage_mix=0.):
        self.names=sorted(p.stem for p in (Path(root)/'labels').glob('*.tif'))
        self.samples=[read_sample(root,n) for n in self.names]
        self.events=[EVENTS.index(n.rsplit('_',1)[0]) for n in self.names]
        self.crop,self.length,self.holdout,self.seed=crop,length,holdout,seed
        self.damage_mix=damage_mix
        self.coords=[]
        for x,y in self.samples:
            self.coords.append([np.argwhere(y[:,:768] == c) if holdout else np.argwhere(y==c)
                                for c in range(1,4)])
        self.boxes=[]
        if damage_mix:
            for x,y in self.samples:
                yy=y[:,:768] if holdout else y
                boxes=[]
                for c in (1,2,3):
                    n,cc,stats,cen=cv2.connectedComponentsWithStats((yy==c).astype(np.uint8),8)
                    boxes.append([tuple(b[:4]) for b in stats[1:] if b[4]>=64 and b[2]>=8 and b[3]>=8])
                self.boxes.append(boxes)

    def __len__(self): return self.length

    def __getitem__(self,i):
        rng=np.random.default_rng(self.seed*10000000+i)
        idx=int(rng.integers(len(self.samples)))
        x,y=self.samples[idx]
        h,w=y.shape
        if self.holdout: w=768
        scale=float(np.exp(rng.uniform(np.log(.65),np.log(1.7))))
        size=min(int(round(self.crop*scale)),h,w)
        if rng.random()<.35:
            points=self.coords[idx][int(rng.integers(3))]
            if len(points):
                cy,cx=points[int(rng.integers(len(points)))]
                top=int(np.clip(cy-rng.integers(size),0,h-size))
                left=int(np.clip(cx-rng.integers(size),0,w-size))
            else:
                top,left=int(rng.integers(h-size+1)),int(rng.integers(w-size+1))
        else:
            top,left=int(rng.integers(h-size+1)),int(rng.integers(w-size+1))
        x=x[top:top+size,left:left+size].copy()
        y=y[top:top+size,left:left+size].copy()
        x=cv2.resize(x,(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
        y=cv2.resize(y,(self.crop,self.crop),interpolation=cv2.INTER_NEAREST)
        if self.damage_mix and rng.random()<self.damage_mix:
            n,cc,stats,cen=cv2.connectedComponentsWithStats((y>0).astype(np.uint8),8)
            valid=[j for j in range(1,n) if 80<=stats[j,4]<=15000 and stats[j,2]>=8 and stats[j,3]>=8]
            if valid:
                j=int(rng.choice(valid));tx,ty,tw,th,area=stats[j]
                c=int(rng.integers(1,4))
                sid=idx if rng.random()<.85 else int(rng.integers(len(self.samples)))
                boxes=self.boxes[sid][c-1]
                if boxes:
                    sx,sy,sw,sh=boxes[int(rng.integers(len(boxes)))]
                    pad=int(rng.integers(8,25))
                    y0,y1=max(0,ty-pad),min(self.crop,ty+th+pad)
                    x0,x1=max(0,tx-pad),min(self.crop,tx+tw+pad)
                    sy0,sy1=max(0,sy-int(pad*sh/th)),min(1024,sy+sh+int(pad*sh/th))
                    sx0,sx1=max(0,sx-int(pad*sw/tw)),min(768 if self.holdout else 1024,sx+sw+int(pad*sw/tw))
                    source=self.samples[sid][0][sy0:sy1,sx0:sx1,3]
                    source=cv2.resize(source,(x1-x0,y1-y0)).astype(np.float32)
                    mask=(cc[y0:y1,x0:x1]==j).astype(np.float32)
                    alpha=cv2.dilate(mask,np.ones((11,11),np.uint8))
                    alpha=cv2.GaussianBlur(alpha,(15,15),4)
                    # Preserve neighbouring buildings' measurements and labels.
                    alpha[(y[y0:y1,x0:x1]>0)&(mask==0)]=0
                    target=x[y0:y1,x0:x1,3].astype(np.float32)
                    x[y0:y1,x0:x1,3]=(target*(1-alpha)+source*alpha).clip(0,255).astype(np.uint8)
                    y[cc==j]=c
        k=int(rng.integers(4))
        x,y=np.rot90(x,k),np.rot90(y,k)
        if rng.random()<.5: x,y=x[:,::-1],y[:,::-1]
        x=x.astype(np.float32)/255
        if rng.random()<.85:
            optical=x[:,:,:3]
            optical=optical*rng.uniform(.8,1.2)+rng.uniform(-.08,.08)
            optical=(optical-optical.mean((0,1),keepdims=True))*rng.uniform(.8,1.2)+optical.mean((0,1),keepdims=True)
            optical=optical*rng.uniform(.88,1.12,(1,1,3))
            if rng.random()<.25:
                gray=optical.mean(-1,keepdims=True)
                optical=.65*optical+.35*gray
            x[:,:,:3]=np.clip(optical,0,1)
        if rng.random()<.85:
            sar=x[:,:,3]
            sar=np.maximum(sar,0)**rng.uniform(.8,1.2)*rng.uniform(.85,1.15)+rng.uniform(-.035,.035)
            x[:,:,3]=np.clip(sar,0,1)
        if rng.random()<.12:
            x[:,:,:3]=cv2.GaussianBlur(x[:,:,:3],(3,3),rng.uniform(.1,.8))
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(y).astype(np.int64)),self.events[idx]
