import json,math
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
cv2.setNumThreads(0)

class ObjectCrops(Dataset):
    def __init__(self,train=True,all_data=False,length=100000,size=256,seed=31):
        self.rows=json.load(open('train_meta_geo.json'))['samples'];self.stats=json.load(open('geo_stats.json'))
        a=np.load('/app/cache/objects/metadata.npy')
        valid=np.array([self.rows[i]['val'] for i in a[:,0]])
        self.objects=a[(~valid if not all_data else np.ones(len(a),bool)) if train else valid]
        self.train=train;self.length=length if train else len(self.objects);self.size=size;self.seed=seed;self.cache={};self.ccache={}
        self.pools=[np.flatnonzero(self.objects[:,6:9].argmax(1)==k) for k in range(3)]
    def __len__(self):return self.length
    def choose_object(self,rng):
        k=int(rng.choice(3,p=[.5,.3,.2]));return int(rng.choice(self.pools[k]))
    def __getitem__(self,index):
        rng=np.random.default_rng(self.seed+index*1009)
        if self.train:
            index=self.choose_object(rng)
        z=self.objects[index];tile,component,x0,y0,w,h=z[:6];r=self.rows[tile];name=r['name']
        classes=getattr(self,'num_classes',3);area=z[6+classes]
        region_root=self.region_roots[int(z[-1])] if hasattr(self,'region_roots') else '/app/cache/objects'
        region_key=(name,region_root)
        if name not in self.cache:
            self.cache[name]=np.load('/app/cache/bright/'+name+'.npy',mmap_mode='r')
        if region_key not in self.ccache:self.ccache[region_key]=np.load(region_root+'/'+name+'.npy',mmap_mode='r')
        a=self.cache[name];cc=self.ccache[region_key];cx=x0+w/2;cy=y0+h/2
        factor=rng.uniform(1.5,2.4) if self.train else 2.
        side=float(np.clip(max(w,h)*factor+24,64,1024))
        if self.train:cx+=rng.uniform(-.04,.04)*side;cy+=rng.uniform(-.04,.04)*side
        radius=math.ceil(side*.72)+3;left=max(0,int(cx)-radius);top=max(0,int(cy)-radius);right=min(1024,int(cx)+radius+1);bottom=min(1024,int(cy)+radius+1)
        image=np.ascontiguousarray(a[top:bottom,left:right,:4]);mask=(cc[top:bottom,left:right]==component).astype(np.float32)
        angle=float(rng.uniform(0,360)) if self.train else 0.
        matrix=cv2.getRotationMatrix2D((cx-left,cy-top),angle,self.size/side)
        matrix[:,2]+=np.array([self.size/2-(cx-left),self.size/2-(cy-top)])
        image=cv2.warpAffine(image,matrix,(self.size,self.size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        mask=cv2.warpAffine(mask,matrix,(self.size,self.size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        if self.train and rng.random()<.5:image=image[:,::-1];mask=mask[:,::-1]
        image=image.astype(np.float32)/255
        missing=(image[:,:,:3].max(-1)==0) if classes==4 else None
        if self.train:
            if rng.random()<.7:
                image[:,:,:3]=np.power(image[:,:,:3],rng.uniform(.8,1.25))*rng.uniform(.85,1.15,size=(1,1,3))+rng.uniform(-.04,.04)
            if rng.random()<.6:image[:,:,3]=np.power(image[:,:,3],rng.uniform(.8,1.25))*rng.uniform(.8,1.2)
            np.clip(image,0,1,out=image)
            if missing is not None:image[:,:,:3][missing]=0
        geo=np.array(r['geo']);center=geo[0]+(x0+w/2)*(geo[1]-geo[0])/1024+(y0+h/2)*(geo[2]-geo[0])/1024
        coords=((center-np.array(self.stats[name.rsplit('_',1)[0]]['mean']))/1000).astype(np.float32)
        if self.train:coords+=rng.normal(0,.025,2).astype(np.float32)
        gsd=np.linalg.norm(geo[1]-geo[0])/1024/math.cosh(center[1]/6378137.)
        geom=np.array([np.log(max(w,h)*gsd/20),np.log(min(w,h)*gsd/20),area/(w*h),np.log(side*gsd/50)],np.float32)
        target=z[6:6+classes].astype(np.float32)/area
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))),torch.from_numpy(mask[None].copy()),r['event'],torch.from_numpy(geom),torch.from_numpy(coords),torch.from_numpy(target),area


class ProposalCrops(ObjectCrops):
    """Mix predicted regions with labelled shapes, keeping the original tile holdout."""
    def __init__(self,proposal_dir,train=True,all_data=False,length=100000,size=256,seed=31,mix_ground_truth=.35):
        self.rows=json.load(open('train_meta_geo.json'))['samples'];self.stats=json.load(open('geo_stats.json'))
        self.num_classes=4;self.region_roots=[proposal_dir,'/app/cache/objects']
        proposals=np.load(proposal_dir+'/metadata.npy')
        proposals=np.column_stack([proposals,np.zeros(len(proposals),np.int64)])
        arrays=[proposals]
        if train and mix_ground_truth:
            truth=np.load('/app/cache/objects/metadata.npy')
            truth=np.column_stack([truth[:,:6],np.zeros(len(truth),np.int64),truth[:,6:],np.ones(len(truth),np.int64)])
            arrays.append(truth)
        a=np.concatenate(arrays);valid=np.array([self.rows[i]['val'] for i in a[:,0]])
        self.objects=a[(~valid if not all_data else np.ones(len(a),bool)) if train else valid]
        self.train=train;self.length=length if train else len(self.objects);self.size=size;self.seed=seed;self.cache={};self.ccache={}
        majority=self.objects[:,6:10].argmax(1)
        self.pools=[np.flatnonzero(majority==k) for k in range(4)]
        self.source_pools=[[np.flatnonzero((majority==k)&(self.objects[:,-1]==s)) for k in range(4)] for s in range(2)]
        self.mix_ground_truth=mix_ground_truth

    def choose_object(self,rng):
        k=int(rng.choice(4,p=[.15,.45,.25,.15]))
        source=int(k>0 and rng.random()<self.mix_ground_truth)
        pool=self.source_pools[source][k]
        if not len(pool):pool=self.pools[k]
        return int(rng.choice(pool))
