"""Augmentation and data loading, using only supplied training masks and generated labels."""
import json, random, math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools import mask as mu
cv2.setNumThreads(0)

class AugmentedShips(Dataset):
    def __init__(self, size=640, length=100000, copy_paste=.6, pseudo=None, labeled_prob=.5, holdout=(), mode='det', scale=(.65,1.6), native_prob=0., balance=False, pseudo_copy=False, border_mode='reflect'):
        self.size=size; self.length=length; self.cp=copy_paste; self.mode=mode; self.scale=scale; self.native_prob=native_prob;self.border_mode=border_mode
        p=json.load(open('/app/data/train/annotations.json'))
        self.items=[]; self.objects=[]
        for im in p['images']:
            if im['file_name'].split('_')[0] in holdout:continue
            image=cv2.imread('/app/data/train/images/'+im['file_name'],cv2.IMREAD_GRAYSCALE)
            label=np.zeros(image.shape,np.uint16)
            for k,a in enumerate([a for a in p['annotations'] if a['image_id']==im['id']],1):
                mask=mu.decode(mu.merge(mu.frPyObjects(a['segmentation'],*image.shape)))
                label[mask>0]=k
            self.items.append((image,label))
            for k in np.unique(label)[1:]:
                yy,xx=np.where(label==k); x0,x1=xx.min(),xx.max()+1; y0,y1=yy.min(),yy.max()+1
                if max(x1-x0,y1-y0)>250 or min(x0,y0,800-x1,800-y1)<4:continue
                margin=max(5,round(min(x1-x0,y1-y0)*.45))
                x0=max(0,x0-margin);y0=max(0,y0-margin);x1=min(800,x1+margin);y1=min(800,y1+margin)
                crop=image[y0:y1,x0:x1].copy();mask=(label[y0:y1,x0:x1]==k).astype(np.uint8)
                # Copy offshore vessels with their immediate SAR context.
                border=np.concatenate((crop[0],crop[-1],crop[:,0],crop[:,-1]))
                if np.mean(border)<65:self.objects.append((crop,mask))
        self.pseudo=[]
        if pseudo:
            self.pseudo=sorted(Path(pseudo).glob('*.npz'))
        self.pseudo_objects=[]
        if pseudo_copy:
            for pp in self.pseudo:
                obj=np.load(pp);label=obj['label'];image=cv2.imread('/app/data/unlabeled/images/'+pp.stem+'.jpg',cv2.IMREAD_GRAYSCALE)
                for ident in np.unique(label):
                    if ident==0 or ident==65535:continue
                    if 'confidence' in obj and ident<=len(obj['confidence']) and obj['confidence'][ident-1]<.6:continue
                    ys,xs=np.where(label==ident)
                    if len(xs)<12:continue
                    x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
                    if max(x1-x0,y1-y0)>250 or min(x0,y0,800-x1,800-y1)<4:continue
                    margin=max(5,round(min(x1-x0,y1-y0)*.45));x0=max(0,x0-margin);x1=min(800,x1+margin);y0=max(0,y0-margin);y1=min(800,y1+margin)
                    crop=image[y0:y1,x0:x1].copy();mask=(label[y0:y1,x0:x1]==ident).astype(np.uint8);border=np.concatenate((crop[0],crop[-1],crop[:,0],crop[:,-1]))
                    if border.mean()<65:self.pseudo_objects.append((crop,mask))
            print('pseudo copy-paste donors',len(self.pseudo_objects),flush=True)
        self.labeled_prob=labeled_prob
        self.item_weights=[max(1,float(np.sqrt(len(np.unique(lab))-1))) for _,lab in self.items] if balance else None
        self.pseudo_weights=None
        if balance and self.pseudo:
            self.pseudo_weights=[max(1,float(np.sqrt(len(np.load(pp)["confidence"])))) for pp in self.pseudo]
    def __len__(self):return self.length
    def load_item(self):
        if self.pseudo and random.random()>self.labeled_prob:
            pp=random.choices(self.pseudo,weights=self.pseudo_weights,k=1)[0];p=np.load(pp)
            image=cv2.imread('/app/data/unlabeled/images/'+pp.stem+'.jpg',cv2.IMREAD_GRAYSCALE)
            label=p['label'].astype(np.uint16)
            return image,label
        image,label=random.choices(self.items,weights=self.item_weights,k=1)[0]
        return image.copy(),label.copy()
    def __getitem__(self,index):
        im,lab=self.load_item();sz=self.size
        if random.random()<self.cp and self.objects:
            for _ in range(random.randint(1,5)):
                pool=self.pseudo_objects if self.pseudo_objects and random.random()<.7 else self.objects
                obj,mask=random.choice(pool); f=math.exp(random.uniform(math.log(.6),math.log(1.8)))
                h,w=obj.shape; th=max(5,round(h*f));tw=max(5,round(w*f))
                if max(th,tw)>min(im.shape)*.7:continue
                obj=cv2.resize(obj,(tw,th),interpolation=cv2.INTER_LINEAR);mask=cv2.resize(mask,(tw,th),interpolation=cv2.INTER_NEAREST)
                k=random.randrange(4);obj=np.rot90(obj,k).copy();mask=np.rot90(mask,k).copy()
                if random.random()<.5:obj=obj[:,::-1].copy();mask=mask[:,::-1].copy()
                h,w=obj.shape
                for retry in range(8):
                    y=random.randrange(im.shape[0]-h+1);x=random.randrange(im.shape[1]-w+1)
                    if lab[y:y+h,x:x+w].any():continue
                    dest=im[y:y+h,x:x+w]
                    if np.median(dest)>70 or np.percentile(dest,90)>155:continue
                    alpha=cv2.GaussianBlur(cv2.dilate(mask,np.ones((5,5),np.uint8)).astype(np.float32),(5,5),1)
                    alpha[mask>0]=1
                    im[y:y+h,x:x+w]=np.clip(dest*(1-alpha)+obj*alpha,0,255).astype(np.uint8)
                    reg=lab[y:y+h,x:x+w];reg[mask>0]=int(lab[lab<65535].max())+1
                    break
        # Random scale and arbitrary orientation, then a crop, usually containing a ship.
        h,w=im.shape; f=math.exp(random.uniform(math.log(self.scale[0]),math.log(self.scale[1])))
        ang=random.uniform(-180,180) if random.random()<.7 else random.randrange(4)*90
        if random.random()<self.native_prob:f=1.;ang=random.randrange(4)*90
        mat=cv2.getRotationMatrix2D((w/2,h/2),ang,f)
        ids=np.unique(lab);ids=ids[(ids>0)&(ids<65535)]
        if random.random()<.7 and len(ids):
            ident=random.choice(ids)
            ys,xs=np.where(lab==ident);cx=float(xs.mean());cy=float(ys.mean())
            xy=mat@np.array([cx,cy,1.]); ox=random.uniform(sz*.12,sz*.88);oy=random.uniform(sz*.12,sz*.88)
            mat[0,2]+=ox-xy[0];mat[1,2]+=oy-xy[1]
        else:
            mat[0,2]+=(sz-w)/2+random.uniform(-w*.28,w*.28)
            mat[1,2]+=(sz-h)/2+random.uniform(-h*.28,h*.28)
        if f==1. and ang%90==0:mat[:,2]=np.round(mat[:,2])
        im=cv2.warpAffine(im,mat,(sz,sz),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101 if self.border_mode=='reflect' else cv2.BORDER_CONSTANT,borderValue=float(np.median(im)))
        # Reflecting both image and labels keeps every reflected ship annotated.
        lab=cv2.warpAffine(lab,mat,(sz,sz),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101 if self.border_mode=='reflect' else cv2.BORDER_CONSTANT)
        if random.random()<.5:im=im[:,::-1];lab=lab[:,::-1]
        im=im.astype(np.float32)/255.
        if random.random()<.8:
            im=np.power(im,random.uniform(.75,1.35))*random.uniform(.75,1.3)+random.uniform(-.025,.025)
        if random.random()<.15:
            im=cv2.GaussianBlur(im,(3,3),random.uniform(.3,.75))
        if random.random()<.2:
            im+=np.random.normal(0,random.uniform(.002,.018),im.shape).astype(np.float32)
        im=np.clip(im,0,1)
        image=torch.from_numpy(np.ascontiguousarray(np.stack([im]*3)))
        ids=np.unique(lab);ids=ids[(ids>0)&(ids<65535)];masks=[];boxes=[]
        for k in ids:
            m=(lab==k);ys,xs=np.where(m)
            if len(xs)<5 or xs.max()<=xs.min() or ys.max()<=ys.min():continue
            nc,components,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
            if nc>2 and stats[1:,4].max()<.9*len(xs):
                for ident in range(1,nc):
                    cx,cy,cw,ch,ca=stats[ident]
                    if ca<5 or cw<2 or ch<2:continue
                    masks.append(components==ident);boxes.append([cx,cy,cx+cw,cy+ch])
            else:
                masks.append(m);boxes.append([xs.min(),ys.min(),xs.max()+1,ys.max()+1])
        if self.mode=='seg':
            union=np.zeros((sz,sz),np.float32);inner=np.zeros_like(union)
            for m in masks:
                union[m]=1
                # A separate interior prediction supports separating adjacent instances.
                distance=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
                inner=np.maximum(inner,np.clip(distance/3,0,1))
            return image,torch.from_numpy(np.stack([union,inner,(lab!=65535).astype(np.float32)]))
        ignore_boxes=[]
        nc,_,stats,_=cv2.connectedComponentsWithStats((lab==65535).astype(np.uint8),8)
        for ix,iy,iw,ih,ia in stats[1:]:
            if ia>=4:ignore_boxes.append([ix,iy,ix+iw,iy+ih])
        target={'ignore_boxes':torch.tensor(ignore_boxes,dtype=torch.float32).reshape(-1,4),'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                'labels':torch.ones(len(masks),dtype=torch.int64),
                'masks':torch.from_numpy(np.stack(masks).astype(np.uint8)) if masks else torch.zeros((0,sz,sz),dtype=torch.uint8)}
        return image,target

def collate(batch):return tuple(zip(*batch))
