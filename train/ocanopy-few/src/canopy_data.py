import json, os
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class CanopyCrops(Dataset):
    def __init__(self,split='train',size=448,length=100000,seed=42,cache=None,scale_aug=0.0,geometry='d4',return_scene=False):
        self.cache=Path(cache or os.environ['CANOPY_CACHE']); self.size=size;self.length=length;self.seed=seed;self.scale_aug=scale_aug;self.geometry=geometry
        self.return_scene=return_scene
        if return_scene and geometry!='none':raise ValueError('Scene training currently requires preserved orientation')
        all_ids=json.loads((self.cache/'ids.json').read_text())
        use=all_ids if split=='all' else json.loads(Path(__file__).with_name('split.json').read_text())[split]
        self.indices=[all_ids.index(i) for i in use]
        self.images=np.load(self.cache/'images.npy',mmap_mode='r')
        self.heights=np.load(self.cache/'heights.npy',mmap_mode='r')
        self.masks=np.load(self.cache/'masks.npy',mmap_mode='r')
    def __len__(self):return self.length
    def __getitem__(self,idx):
        cv2.setNumThreads(0)
        rng=np.random.default_rng((self.seed,idx))
        index=self.indices[rng.integers(len(self.indices))]
        c=self.size
        if self.scale_aug and rng.random()<.5: c=int(c*rng.uniform(1-self.scale_aug,1+self.scale_aug))
        c=min(c,667)
        top,left=rng.integers(668-c,size=2)
        sl=(slice(top,top+c),slice(left,left+c))
        x=self.images[index,:,sl[0],sl[1]]; y=self.heights[index,sl[0],sl[1]];mask=self.masks[index,sl[0],sl[1]]
        if c!=self.size:
            x=cv2.resize(x.transpose(1,2,0),(self.size,self.size),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
            y=cv2.resize(y,(self.size,self.size),interpolation=cv2.INTER_NEAREST)
            mask=cv2.resize(mask,(self.size,self.size),interpolation=cv2.INTER_NEAREST)
        k=int(rng.integers(4)) if self.geometry=='d4' else 0;x=np.rot90(x,k,axes=(1,2));y=np.rot90(y,k);mask=np.rot90(mask,k)
        if self.geometry!='none' and rng.random()<.5:x=x[...,::-1];y=y[:,::-1];mask=mask[:,::-1]
        result=(torch.from_numpy(x.copy()),torch.from_numpy(y.astype(np.float32)*.1),torch.from_numpy(mask.copy()))
        return result+(torch.from_numpy(self.images[index].copy()),) if self.return_scene else result

class CanopyValidation(Dataset):
    def __init__(self,split='val',cache=None):
        cache=Path(cache or os.environ['CANOPY_CACHE'])
        all_ids=json.loads((cache/'ids.json').read_text())
        self.ids=json.loads(Path(__file__).with_name('split.json').read_text())[split]
        # Short end-to-end tests only: CANOPY_VAL_LIMIT=n keeps the first n holdout tiles.
        self.ids=self.ids[:int(os.environ.get('CANOPY_VAL_LIMIT','0')) or None]
        self.indices=[all_ids.index(i) for i in self.ids]
        self.images=np.load(cache/'images.npy',mmap_mode='r')
        self.heights=np.load(cache/'heights.npy',mmap_mode='r')
        self.masks=np.load(cache/'masks.npy',mmap_mode='r')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=self.indices[i]
        return torch.from_numpy(self.images[j].copy()),torch.from_numpy(self.heights[j].astype(np.float32)*.1),torch.from_numpy(self.masks[j].copy()),self.ids[i]
