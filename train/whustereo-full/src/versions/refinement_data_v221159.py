from pathlib import Path
import random,json
import numpy as np,tifffile,cv2,torch
import torch.nn.functional as F
from torch.utils.data import Dataset
cv2.setNumThreads(0)
class RefinePairs(Dataset):
    def __init__(self,ids,teachers,physical,crop=(384,512),augment=True,confidences=None,matching=False,dual_dino=False,bias_jitter=0.,sgm_dir=None):
        self.ids=ids;self.teachers=[Path(x) for x in teachers];self.physical=Path(physical);self.crop=crop;self.augment=augment
        self.confidences=[Path(x) for x in confidences] if confidences else None
        self.matching=matching
        self.dual_dino=dual_dino
        self.bias_jitter=bias_jitter
        self.sgm_dir=Path(sgm_dir) if sgm_dir else None
        if sgm_dir and not (confidences and matching):raise ValueError('Auxiliary evidence requires confidence and matching inputs')
        if matching and not confidences:raise ValueError('Matching inputs require confidence maps')
        if self.confidences and len(self.confidences)!=len(self.teachers):raise ValueError('One uncertainty map is required for each matcher')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        name=self.ids[i]+'.tif'
        l=tifffile.imread('/app/data/train/inputs/left/'+name).astype(np.float32)
        r=tifffile.imread('/app/data/train/inputs/right/'+name).astype(np.float32)
        l=np.clip((l-l.mean())/max(l.std(),1e-6),-6,6);r=np.clip((r-r.mean())/max(r.std(),1e-6),-6,6)
        g=tifffile.imread('/app/data/train/labels/'+name).astype(np.float32)
        physical=tifffile.imread(self.physical/name).astype(np.float32)
        yy,xx=np.mgrid[:1024,:1024].astype(np.float32)
        wr=cv2.remap(r,xx-physical,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ps=np.stack([tifffile.imread(p/name).astype(np.float32) for p in self.teachers])
        uncertainty=np.stack([tifffile.imread(p/name).astype(np.float32) for p in self.confidences]) if self.confidences else None
        costs=None
        if self.matching:
            from photometric import matching_costs
            costs=matching_costs(l,r,physical)
        auxiliary=None
        if self.sgm_dir:
            from classical_evidence import auxiliary_features
            auxiliary=auxiliary_features(tifffile.imread(self.sgm_dir/name).astype(np.float32),physical)
        feat=torch.from_numpy(np.load('/app/dino_cache/left/'+self.ids[i]+'.npy').astype(np.float32))
        if self.dual_dino:feat=torch.cat([feat,torch.from_numpy(np.load('/app/dinov2_cache/left/'+self.ids[i]+'.npy').astype(np.float32))])
        if self.augment:
            if self.bias_jitter:
                jitter=np.random.normal(0,self.bias_jitter)+np.random.normal(0,self.bias_jitter*.25,size=(ps.shape[0],1,1))
                ps=ps+jitter.astype(np.float32)
            h,w=self.crop;y=random.randrange(1024-h+1);x=random.randrange(1024-w+1)
            arrays=[a[y:y+h,x:x+w] for a in (l,wr,physical,g)];ps=ps[:,y:y+h,x:x+w]
            if uncertainty is not None:uncertainty=uncertainty[:,y:y+h,x:x+w]
            if costs is not None:costs=costs[:,y:y+h,x:x+w]
            if auxiliary is not None:auxiliary=auxiliary[:,y:y+h,x:x+w]
            gy=((torch.arange(h//16,dtype=torch.float32)+.5)*16+y)/1024*2-1
            gx=((torch.arange(w//16,dtype=torch.float32)+.5)*16+x)/1024*2-1
            yy,xx=torch.meshgrid(gy,gx,indexing='ij');feat=F.grid_sample(feat[None],torch.stack([xx,yy],-1)[None],align_corners=False,padding_mode='border')[0]
            if random.random()<.5:
                arrays=[a[::-1] for a in arrays];ps=ps[:,::-1];feat=feat.flip(-2)
                if uncertainty is not None:uncertainty=uncertainty[:,::-1]
                if costs is not None:costs=costs[:,::-1]
                if auxiliary is not None:auxiliary=auxiliary[:,::-1]
            if random.random()<.5:
                arrays=[a[:,::-1] for a in arrays];ps=ps[:,:,::-1];feat=feat.flip(-1)
                if uncertainty is not None:uncertainty=uncertainty[:,:,::-1]
                if costs is not None:costs=costs[:,:,::-1]
                if auxiliary is not None:auxiliary=auxiliary[:,:,::-1]
            l,wr,physical,g=arrays
            gain=random.uniform(.9,1.1);bias=random.uniform(-.1,.1);l=l*gain+bias;wr=wr*gain+bias
            if costs is not None:costs=costs*gain
        arr=[torch.from_numpy(np.ascontiguousarray(a))[None] for a in (l,wr,physical,g)]
        result=(arr[0],arr[1],arr[2],torch.from_numpy(np.ascontiguousarray(ps)),feat.half())
        if uncertainty is not None:result+=(torch.from_numpy(np.ascontiguousarray(uncertainty)),)
        if costs is not None:result+=(torch.from_numpy(np.ascontiguousarray(costs)),)
        if auxiliary is not None:result+=(torch.from_numpy(np.ascontiguousarray(auxiliary)),)
        return result+(arr[3],)
