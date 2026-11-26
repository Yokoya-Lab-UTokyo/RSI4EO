"""Train the local instance mask network using only supplied training annotations."""
import argparse
import json
import math
import os
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler
from pycocotools import mask as mu
from refiner import build_refiner, crop_geometry, crop_patch, make_input


@lru_cache(maxsize=128)
def read_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


class CropDataset(Dataset):
    def __init__(self, annotations, train=True, label_shift=0., hard_raw='', size=192, hard_fraction=.5):
        d = json.load(open(annotations))
        self.images = {im['id']: im for im in d['images']}
        self.items = []
        self.allboxes = {}
        self.train = train
        self.label_shift = label_shift
        self.size = size
        self.hard_fraction = hard_fraction
        for a in d['annotations']:
            im = self.images[a['image_id']]
            m = mu.decode(mu.merge(mu.frPyObjects(a['segmentation'], im['height'], im['width'])))
            ys,xs = np.where(m)
            if len(xs) < 1:
                continue
            box = np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],np.float32)
            x1,y1,x2,y2 = box.astype(int)
            self.items.append((a['image_id'],box,m[y1:y2,x1:x2].copy()))
            self.allboxes.setdefault(a['image_id'], []).append(box)
        self.allboxes = {k: np.array(v) for k,v in self.allboxes.items()}
        self.hard = []
        if hard_raw:
            by_image={}
            for idx,(image_id,box,mask) in enumerate(self.items):by_image.setdefault(image_id,[]).append(idx)
            for image_id,im in self.images.items():
                file=Path(hard_raw)/(Path(im['file_name']).stem+'.npz')
                if not file.exists():continue
                d=np.load(file);boxes=d['boxes'];scores=d['scores']
                inds=by_image.get(image_id,[])
                gt=np.array([self.items[i][1] for i in inds])
                for box,score in zip(boxes,scores):
                    if score<.03 or min(box[2:]-box[:2])<2:continue
                    if len(gt):
                        inter=np.maximum(0,np.minimum(gt[:,2:],box[2:])-np.maximum(gt[:,:2],box[:2])).prod(1)
                        iou=inter/((gt[:,2:]-gt[:,:2]).prod(1)+(box[2:]-box[:2]).prod()-inter+1e-6)
                        match=int(iou.argmax());best=iou[match]
                    else:best=0
                    if best<.1:self.hard.append((image_id,box.copy(),-1))
                    elif best>.4:self.hard.append((image_id,box.copy(),inds[match]))
            print(f'Loaded {len(self.hard)} real detector crops, {sum(x[2]<0 for x in self.hard)} negatives',flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        rng = np.random.default_rng() if self.train else np.random.default_rng(index+12345)
        image_id, gtbox, mask = self.items[index]
        hard_box=None;hard_negative=False
        if self.train and self.hard and rng.random()<self.hard_fraction:
            image_id,hard_box,match=self.hard[rng.integers(len(self.hard))]
            hard_negative=match<0
            if match>=0:_,gtbox,mask=self.items[match]
        im = self.images[image_id]
        gray = read_gray('/app/data/train/images/'+im['file_name'])
        box = gtbox.copy() if hard_box is None else hard_box.copy()
        wh = box[2:]-box[:2]
        center = (box[:2]+box[2:])/2
        negative = hard_negative or (self.train and hard_box is None and rng.random() < 0.18)
        if negative and hard_box is None:
            center = rng.uniform([0,0],[gray.shape[1],gray.shape[0]])
            allboxes = self.allboxes[image_id]
            near = np.maximum(np.minimum(allboxes[:,2:],center+wh*.65)-np.maximum(allboxes[:,:2],center-wh*.65),0)
            if (near.prod(1)>0).any():
                negative = False
                center = (box[:2]+box[2:])/2
        jitter = (.035 if hard_box is not None else .10) if self.train else .055
        center += rng.normal(0,jitter,2)*np.maximum(wh,8)
        wh *= np.exp(rng.normal(0,.13 if self.train else .07,2))
        box = np.concatenate([center-wh/2,center+wh/2])
        crop = crop_geometry(box, margin=rng.uniform(1.45,1.95) if self.train else 1.65)
        patch,prompt,matrix,crop = crop_patch(gray,box,crop,size=self.size)
        if negative:
            target = np.zeros(patch.shape,np.float32)
        else:
            matrix[:,2] += matrix[0,0]*gtbox[:2]
            # Align contour-derived raster labels to image pixel centers before
            # dihedral augmentation. The inverse shift is applied at inference.
            matrix[:,2] += matrix[0,0]*self.label_shift
            target = cv2.warpAffine(mask.astype(np.float32),matrix,patch.shape[::-1],flags=cv2.INTER_LINEAR,borderValue=0)
        if self.train:
            k = rng.integers(4)
            patch,prompt,target = [np.rot90(x,k) for x in [patch,prompt,target]]
            if rng.random()<.5:
                patch,prompt,target = [x[:,::-1] for x in [patch,prompt,target]]
            if rng.random()<.6:
                gamma = rng.uniform(.7,1.4)
                gain = rng.uniform(.8,1.2)
                patch = np.clip((patch.astype(np.float32)/255.)**gamma*255.*gain,0,255).astype(np.uint8)
        return torch.from_numpy(make_input(patch,prompt)), torch.from_numpy(np.ascontiguousarray(target[None]))


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    ious=[]
    for x,y in loader:
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,quality=model(x)
        p=pred>0
        g=y>.5
        inter=(p&g).sum((1,2,3)).float()
        union=(p|g).sum((1,2,3)).float()
        ious.extend((inter/union.clamp(min=1)).cpu().tolist())
    model.train()
    return {'mean_iou':float(np.mean(ious)),'fraction_iou75':float(np.mean(np.array(ious)>.75)),
            'fraction_iou90':float(np.mean(np.array(ious)>.9))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='refiner_split')
    p.add_argument('--split',default='train')
    p.add_argument('--iters',type=int,default=8000)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--init',default='')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--label-shift',type=float,default=0.)
    p.add_argument('--hard-raw',default='')
    p.add_argument('--hard-fraction',type=float,default=.5)
    p.add_argument('--encoder',default='resnet34')
    p.add_argument('--detail',action='store_true')
    p.add_argument('--size',type=int,default=192)
    args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(0)
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    data=CropDataset('splits/'+args.split+'.json',label_shift=args.label_shift,hard_raw=args.hard_raw,size=args.size,hard_fraction=args.hard_fraction)
    val=CropDataset('splits/val.json',False,label_shift=args.label_shift,size=args.size)
    loader=DataLoader(data,batch_size=args.batch,sampler=RandomSampler(data,replacement=True,num_samples=args.iters*args.batch),
                      num_workers=args.workers,pin_memory=True,persistent_workers=True,drop_last=True)
    vloader=DataLoader(val,batch_size=args.batch,num_workers=4,pin_memory=True)
    model=build_refiner(pretrained=not bool(args.init),encoder=args.encoder,detail=args.detail).cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=False)['model'])
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    out=Path('weights')/args.name;out.mkdir(parents=True,exist_ok=True)
    (out/'args.json').write_text(json.dumps(vars(args),indent=2))
    model.train();start=time.time();best=-1;running={}
    for step,(x,y) in enumerate(loader,1):
        lr=args.lr*min(1,step/200)*(.03+.97*.5*(1+math.cos(math.pi*step/args.iters)))
        for g in optim.param_groups:g['lr']=lr
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,quality=model(x)
            pred=pred.float();prob=pred.sigmoid()
            bce=F.binary_cross_entropy_with_logits(pred,y)
            dice=(1-(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
            with torch.no_grad():
                g=y>.5;q=pred>0
                qiou=(g&q).sum((1,2,3)).float()/(g|q).sum((1,2,3)).clamp(min=1)
            qloss=F.mse_loss(quality.float().flatten().sigmoid(),qiou)
            loss=2*bce+dice+.25*qloss
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optim.step()
        decay=min(.999,(step+1)/(step+10))
        with torch.no_grad():
            for k,v in model.state_dict().items():
                if v.is_floating_point():ema[k].lerp_(v.detach(),1-decay)
                else:ema[k].copy_(v)
        for k,v in [('bce',bce),('dice',dice),('quality',qloss)]:running[k]=running.get(k,0.)+float(v.detach())
        if step%50==0:
            row=dict(step=step,elapsed=round(time.time()-start,1),lr=lr,**{k:round(v/50,5) for k,v in running.items()})
            print(json.dumps(row),flush=True)
            with open(out/'train.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            running={}
        if step%args.save_every==0 or step==args.iters:
            torch.save({'model':model.state_dict(),'iteration':step},out/'latest.tmp')
            os.replace(out/'latest.tmp',out/'latest.pth')
            current={k:v.detach().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(ema)
            score=validate(model,vloader)
            print(json.dumps(dict(step=step,validation=score)),flush=True)
            with open(out/'validation.jsonl','a') as f:f.write(json.dumps(dict(step=step,**score))+'\n')
            torch.save({'model':ema,'iteration':step},out/'ema.tmp');os.replace(out/'ema.tmp',out/'ema.pth')
            if score['mean_iou']>best:
                best=score['mean_iou'];torch.save({'model':ema,'iteration':step},out/'best.pth')
            model.load_state_dict(current)


if __name__=='__main__':main()
