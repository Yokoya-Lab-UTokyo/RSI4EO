"""Augmented crops from neural teacher pseudo-labels on unlabelled training tiles."""
from pathlib import Path
import warnings
import cv2,numpy as np,rasterio,torch
from torch.utils.data import Dataset
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

class PseudoCrops(Dataset):
    def __init__(self,root,size,length,seed,scale_aug=.1,conf_temp=2.,geometry='d4',cycle=False,ground_weight=.3,return_scene=False):
        self.root=Path(root);self.size=size;self.length=length;self.seed=seed;self.scale_aug=scale_aug;self.conf_temp=conf_temp;self.geometry=geometry;self.ground_weight=ground_weight
        self.return_scene=return_scene
        if return_scene and geometry!='none':raise ValueError('Scene training currently requires preserved orientation')
        self.ids=sorted(p.stem for p in (self.root/'uncertainty').glob('*.png'))
        if not self.ids:raise RuntimeError('No completed pseudo-labels')
        self.order=np.random.default_rng(seed+100).permutation(len(self.ids)) if cycle else None
    def __len__(self):return self.length
    def __getitem__(self,idx):
        cv2.setNumThreads(0);rng=np.random.default_rng((self.seed,idx));t=self.ids[self.order[idx%len(self.ids)] if self.order is not None else rng.integers(len(self.ids))]
        with rasterio.open('/app/data/train/images/'+t+'.tif') as f:x=f.read()
        scene=x
        y=cv2.imread(str(self.root/'heights'/(t+'.png')),-1)
        std=cv2.imread(str(self.root/'uncertainty'/(t+'.png')),-1).astype(np.float32)/16.
        c=self.size
        if self.scale_aug and rng.random()<.5:c=min(667,int(c*rng.uniform(1-self.scale_aug,1+self.scale_aug)))
        top,left=rng.integers(668-c,size=2);sl=(slice(top,top+c),slice(left,left+c))
        x=x[:,sl[0],sl[1]];y=y[sl];std=std[sl]
        nir=x[3].astype(np.float32);red=x[0].astype(np.float32)
        ndvi=(nir-red)/(nir+red+1.)
        # Focus on vegetation and confidently bare ground. Disagreement reduces influence.
        m=np.exp(-std/self.conf_temp)*(std<4.)*np.where((ndvi>.25)|(y<20),1.,.25)*np.where(y>=20,1.,self.ground_weight)
        if c!=self.size:
            x=cv2.resize(x.transpose(1,2,0),(self.size,self.size),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
            y=cv2.resize(y,(self.size,self.size),interpolation=cv2.INTER_NEAREST)
            m=cv2.resize(m,(self.size,self.size),interpolation=cv2.INTER_LINEAR)
        k=int(rng.integers(4)) if self.geometry=='d4' else 0;x=np.rot90(x,k,axes=(1,2));y=np.rot90(y,k);m=np.rot90(m,k)
        if self.geometry!='none' and rng.random()<.5:x=x[...,::-1];y=y[:,::-1];m=m[:,::-1]
        result=(torch.from_numpy(x.copy()),torch.from_numpy(y.astype(np.float32)*.1),torch.from_numpy(m.astype(np.float32).copy()))
        return result+(torch.from_numpy(scene.copy()),) if self.return_scene else result
