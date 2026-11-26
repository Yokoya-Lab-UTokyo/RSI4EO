"""Geometric, radiometric and style augmentation of the six labelled tiles."""
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

cv2.setNumThreads(0)


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


class Crops(Dataset):
    def __init__(self, crop=512, length=100000, seed=0, scale=(.65,1.7), aug=1., balanced=.5, pseudo=None, pseudo_prob=.5, style=None, pseudo_balanced=0., rotate=0., return_weak=False, return_context=False, context_size=504, soft_pseudo=False):
        self.crop, self.length, self.seed = crop, length, seed
        self.scale,self.aug,self.balanced = scale,aug,balanced
        self.rotate=rotate
        self.return_weak=return_weak
        self.return_context=return_context
        self.context_size=context_size
        self.soft_pseudo=soft_pseudo
        if soft_pseudo:assert pseudo and not return_weak and not return_context
        if return_context:assert not rotate, 'Scene crops currently use exact rotations and flips.'
        self.tiles=[]
        self.class_tiles=[[] for _ in range(8)]
        for i,p in enumerate(sorted(Path('/app/data/train/images').glob('*.tif'))):
            x=read_rgb(p)
            y=np.array(Image.open('/app/data/train/labels/'+p.stem+'.png'))
            locations=[]
            for c in range(1,9):
                loc=np.argwhere(y[::4,::4]==c)*4
                locations.append(loc)
                if len(loc): self.class_tiles[c-1].append(i)
            self.tiles.append((x,y,locations))
        self.pseudo = []
        if pseudo:
            self.pseudo = [p for p in sorted(Path(pseudo).glob('*.png')) if Path('/app/data/unlabeled/images',p.stem+'.tif').exists()]
        self.pseudo_prob=pseudo_prob
        self.pseudo_balanced=pseudo_balanced
        self.pseudo_classes=None
        if pseudo and pseudo_balanced:
            stats=np.load(Path(pseudo)/'class_counts.npz')
            assert list(stats['names'])==[p.name for p in self.pseudo]
            self.pseudo_classes=[np.where(stats['counts'][:,c]>256)[0] for c in range(1,9)]
        self.styles=np.load(style) if style else None

    def __len__(self): return self.length

    def __getitem__(self, index):
        rng=np.random.default_rng(self.seed+index*17041)
        ispseudo=bool(self.pseudo and rng.random()<self.pseudo_prob)
        probabilities=None
        target_class=None
        if ispseudo:
            if self.pseudo_classes is not None and rng.random()<self.pseudo_balanced:
                target_class=int(rng.integers(8))
                candidates=self.pseudo_classes[target_class]
                if len(candidates): pi=int(rng.choice(candidates))
                else: pi=int(rng.integers(len(self.pseudo)));target_class=None
            else: pi=int(rng.integers(len(self.pseudo)))
            p=self.pseudo[pi]
            x=read_rgb('/app/data/unlabeled/images/'+p.stem+'.tif')
            y=np.array(Image.open(p))
            if self.soft_pseudo:
                with np.load(p.parent/'probabilities'/(p.stem+'.npz')) as archive:
                    compact=archive['probabilities'].transpose(1,2,0).astype(np.float32)/255.
                probabilities=cv2.resize(compact,(y.shape[1],y.shape[0]),interpolation=cv2.INTER_LINEAR)
            if target_class is not None:
                loc=np.argwhere(y[::4,::4]==target_class+1)*4
                if len(loc): locations={target_class:loc}
                else: target_class=None
        else:
            if rng.random()<self.balanced:
                target_class=int(rng.integers(8))
                ti=int(rng.choice(self.class_tiles[target_class]))
            else: ti=int(rng.integers(len(self.tiles)))
            x,y,locations=self.tiles[ti]
        h,w=y.shape
        side=int(self.crop/rng.uniform(*self.scale))
        side=max(96,min(side,h,w))
        if target_class is not None:
            cy,cx=locations[target_class][rng.integers(len(locations[target_class]))]
            top=int(np.clip(cy-rng.integers(max(1,side//8),max(2,7*side//8)),0,h-side))
            left=int(np.clip(cx-rng.integers(max(1,side//8),max(2,7*side//8)),0,w-side))
        else:
            top,left=int(rng.integers(h-side+1)),int(rng.integers(w-side+1))
        if self.return_context:
            context=cv2.resize(x,(self.context_size,)*2,interpolation=cv2.INTER_LINEAR)
            box=np.array([top/h,left/w,(top+side)/h,(left+side)/w],dtype=np.float32)
        x=x[top:top+side,left:left+side].copy();y=y[top:top+side,left:left+side].copy()
        if probabilities is not None:
            probabilities=cv2.resize(probabilities[top:top+side,left:left+side],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
        x=cv2.resize(x,(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
        y=cv2.resize(y,(self.crop,self.crop),interpolation=cv2.INTER_NEAREST)
        k=int(rng.integers(4))
        x=np.rot90(x,k);y=np.rot90(y,k)
        if probabilities is not None:probabilities=np.rot90(probabilities,k)
        if self.return_context:
            context=np.rot90(context,k)
            for _ in range(k):box=np.array([1-box[3],box[0],1-box[1],box[2]],dtype=np.float32)
        if rng.random()<.5:
            x=x[:,::-1];y=y[:,::-1]
            if probabilities is not None:probabilities=probabilities[:,::-1]
            if self.return_context:
                context=context[:,::-1]
                box=np.array([box[0],1-box[3],box[2],1-box[1]],dtype=np.float32)
        if self.rotate and rng.random()<self.rotate:
            matrix=cv2.getRotationMatrix2D(((self.crop-1)/2,(self.crop-1)/2),rng.uniform(-45,45),1.)
            x=cv2.warpAffine(x,matrix,(self.crop,self.crop),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            y=cv2.warpAffine(y,matrix,(self.crop,self.crop),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            if probabilities is not None:
                probabilities=cv2.warpAffine(probabilities,matrix,(self.crop,self.crop),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        x=np.ascontiguousarray(x).astype(np.float32)/255.
        if self.return_weak: weak=x.copy()
        a=self.aug
        if self.styles is not None and rng.random()<.25:
            stats=self.styles[rng.integers(len(self.styles))]
            mu=x.mean((0,1),keepdims=True);sd=x.std((0,1),keepdims=True)+.01
            s=rng.uniform(.25,.8)
            x=x*(1-s)+((x-mu)/sd*stats[1]+stats[0])*s
        if rng.random()<.85:
            x=(x-x.mean((0,1),keepdims=True))*rng.uniform(1-.3*a,1+.3*a)+x.mean((0,1),keepdims=True)
            x=x*rng.uniform(1-.25*a,1+.25*a)+rng.uniform(-.07*a,.07*a)
            gray=x.mean(2,keepdims=True)
            x=gray+(x-gray)*rng.uniform(max(.1,1-.4*a),1+.4*a)
            x=x*rng.uniform(1-.08*a,1+.08*a,size=(1,1,3))
        x=np.clip(x,0,1)
        if rng.random()<.15:
            x=x**rng.uniform(.7,1.5)
        if rng.random()<.07:
            x=np.repeat(x.mean(2,keepdims=True),3,axis=2)
        if rng.random()<.15:
            x=cv2.GaussianBlur(x,(3,3),rng.uniform(.2,1.2))
        if rng.random()<.1:
            x=np.clip(x+rng.normal(0,rng.uniform(.005,.025),x.shape).astype(np.float32),0,1)
        target=y.astype(np.int64)-1;target[y==0]=255
        result=(torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1),dtype=np.float32)),torch.from_numpy(np.ascontiguousarray(target)),ispseudo)
        if self.return_weak: result=result+(torch.from_numpy(np.ascontiguousarray(weak.transpose(2,0,1))),)
        if self.return_context:result=result+(torch.from_numpy(np.ascontiguousarray(context.transpose(2,0,1),dtype=np.float32))/255.,torch.from_numpy(box))
        if self.soft_pseudo:
            if probabilities is None:probabilities=np.zeros((self.crop,self.crop,8),dtype=np.float32)
            result=result+(torch.from_numpy(np.ascontiguousarray(probabilities.transpose(2,0,1))),)
        return result
