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
    def __getitem__(self,index):
        rng=np.random.default_rng(self.seed+index*1009)
        if self.train:
            k=int(rng.choice(3,p=[.5,.3,.2]));index=int(rng.choice(self.pools[k]))
        z=self.objects[index];tile,component,x0,y0,w,h=z[:6];r=self.rows[tile];name=r['name']
        if name not in self.cache:
            self.cache[name]=np.load('/app/cache/bright/'+name+'.npy',mmap_mode='r');self.ccache[name]=np.load('/app/cache/objects/'+name+'.npy',mmap_mode='r')
        a=self.cache[name];cc=self.ccache[name];cx=x0+w/2;cy=y0+h/2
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
        if self.train:
            if rng.random()<.7:
                image[:,:,:3]=np.power(image[:,:,:3],rng.uniform(.8,1.25))*rng.uniform(.85,1.15,size=(1,1,3))+rng.uniform(-.04,.04)
            if rng.random()<.6:image[:,:,3]=np.power(image[:,:,3],rng.uniform(.8,1.25))*rng.uniform(.8,1.2)
            np.clip(image,0,1,out=image)
        geo=np.array(r['geo']);center=geo[0]+(x0+w/2)*(geo[1]-geo[0])/1024+(y0+h/2)*(geo[2]-geo[0])/1024
        coords=((center-np.array(self.stats[name.rsplit('_',1)[0]]['mean']))/1000).astype(np.float32)
        if self.train:coords+=rng.normal(0,.025,2).astype(np.float32)
        gsd=np.linalg.norm(geo[1]-geo[0])/1024/math.cosh(center[1]/6378137.)
        geom=np.array([np.log(max(w,h)*gsd/20),np.log(min(w,h)*gsd/20),z[9]/(w*h),np.log(side*gsd/50)],np.float32)
        target=z[6:9].astype(np.float32)/z[9]
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))),torch.from_numpy(mask[None].copy()),r['event'],torch.from_numpy(geom),torch.from_numpy(coords),torch.from_numpy(target),z[9]
