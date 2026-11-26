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
    def __init__(self, annotations, train=True, label_shift=0., hard_raw='', size=192, hard_fraction=.5,native_points=0,min_side=24.):
        d = json.load(open(annotations))
        self.images = {im['id']: im for im in d['images']}
        self.items = []
        self.allboxes = {}
        self.train = train
        self.label_shift = label_shift
        self.size = size
        self.hard_fraction = hard_fraction
        self.native_points = native_points
        self.min_side = min_side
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
        crop = crop_geometry(box, margin=rng.uniform(1.45,1.95) if self.train else 1.65,min_side=self.min_side)
        patch,prompt,matrix,crop = crop_patch(gray,box,crop,size=self.size)
        if negative:
            target = np.zeros(patch.shape,np.float32)
        else:
            matrix[:,2] += matrix[0,0]*gtbox[:2]
            # Align contour-derived raster labels to image pixel centers before
            # dihedral augmentation. The inverse shift is applied at inference.
            matrix[:,2] += matrix[0,0]*self.label_shift
            target = cv2.warpAffine(mask.astype(np.float32),matrix,patch.shape[::-1],flags=cv2.INTER_LINEAR,borderValue=0)
        grid=labels=None
        if self.native_points:
            n=self.native_points;uniform=n//2;focus=box if negative else gtbox
            xlo=int(np.floor(crop[0]));ylo=int(np.floor(crop[1]));xhi=max(xlo+1,int(np.ceil(crop[2])));yhi=max(ylo+1,int(np.ceil(crop[3])))
            fx0=int(np.floor(focus[0]))-3;fy0=int(np.floor(focus[1]))-3;fx1=max(fx0+1,int(np.ceil(focus[2]))+3);fy1=max(fy0+1,int(np.ceil(focus[3]))+3)
            px=np.concatenate([rng.integers(xlo,xhi,uniform),rng.integers(fx0,fx1,n-uniform)])
            py=np.concatenate([rng.integers(ylo,yhi,uniform),rng.integers(fy0,fy1,n-uniform)])
            side=float(crop[2]-crop[0])
            grid=np.stack([2*(px+.5+self.label_shift-crop[0])/side-1,2*(py+.5+self.label_shift-crop[1])/side-1],axis=-1).astype(np.float32)
            labels=np.zeros(n,np.float32)
            if not negative:
                inside=(px>=gtbox[0])&(px<gtbox[2])&(py>=gtbox[1])&(py<gtbox[3])
                labels[inside]=mask[py[inside]-int(gtbox[1]),px[inside]-int(gtbox[0])]
            labels[(np.abs(grid)>1).any(1)]=0.
        if self.train:
            k = rng.integers(4)
            patch,prompt,target = [np.rot90(x,k) for x in [patch,prompt,target]]
            if grid is not None:
                for _ in range(k):grid=np.stack([grid[:,1],-grid[:,0]],axis=-1)
            if rng.random()<.5:
                patch,prompt,target = [x[:,::-1] for x in [patch,prompt,target]]
                if grid is not None:grid[:,0]*=-1
            if rng.random()<.6:
                gamma = rng.uniform(.7,1.4)
                gain = rng.uniform(.8,1.2)
                patch = np.clip((patch.astype(np.float32)/255.)**gamma*255.*gain,0,255).astype(np.uint8)
        pair=(torch.from_numpy(make_input(patch,prompt)),torch.from_numpy(np.ascontiguousarray(target[None])))
        if grid is not None:pair=pair+(torch.from_numpy(np.ascontiguousarray(grid)),torch.from_numpy(labels))
        return pair


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    ious=[];native_ious=[]
    for batch in loader:
        x,y=batch[:2]
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,quality=model(x)
        p=pred>0
        g=y>.5
        inter=(p&g).sum((1,2,3)).float()
        union=(p|g).sum((1,2,3)).float()
        ious.extend((inter/union.clamp(min=1)).cpu().tolist())
        if len(batch)>2:
            grid,labels=batch[2].cuda(non_blocking=True),batch[3].cuda(non_blocking=True)>.5
            sampled=F.grid_sample(pred.float().sigmoid(),grid[:,None],align_corners=False)[:,0,0]>.5
            native_ious.extend(((sampled&labels).sum(1)/(sampled|labels).sum(1).clamp(min=1)).cpu().tolist())
    model.train()
    result={'mean_iou':float(np.mean(ious)),'fraction_iou75':float(np.mean(np.array(ious)>.75)),
            'fraction_iou90':float(np.mean(np.array(ious)>.9))}
    if native_ious:result['native_iou']=float(np.mean(native_ious))
    return result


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
    p.add_argument('--dino',action='store_true')
    p.add_argument('--dino-kind',default='sat',choices=['sat','dinov2'])
    p.add_argument('--dino-freeze',type=int,default=12)
    p.add_argument('--dino-lr',type=float,default=.1)
    p.add_argument('--encoder-lr',type=float,default=1.)
    p.add_argument('--native-points',type=int,default=0)
    p.add_argument('--native-weight',type=float,default=2.)
    p.add_argument('--native-loss',default='dice',choices=['dice','lovasz'])
    p.add_argument('--min-side',type=float,default=24.)
    args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(0)
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    data=CropDataset('splits/'+args.split+'.json',label_shift=args.label_shift,hard_raw=args.hard_raw,size=args.size,hard_fraction=args.hard_fraction,native_points=args.native_points,min_side=args.min_side)
    val=CropDataset('splits/val.json',False,label_shift=args.label_shift,size=args.size,native_points=args.native_points,min_side=args.min_side)
    loader=DataLoader(data,batch_size=args.batch,sampler=RandomSampler(data,replacement=True,num_samples=args.iters*args.batch),
                      num_workers=args.workers,pin_memory=True,persistent_workers=True,drop_last=True)
    vloader=DataLoader(val,batch_size=args.batch,num_workers=4,pin_memory=True)
    model=build_refiner(pretrained=not bool(args.init),encoder=args.encoder,detail=args.detail,dino=args.dino,freeze=args.dino_freeze,dino_kind=args.dino_kind).cuda()
    if args.init:
        state=torch.load(args.init,map_location='cpu',weights_only=False)['model']
        if args.dino and not any(k.startswith('base.') for k in state):
            state={'base.'+k:v for k,v in state.items()}
            missing,unexpected=model.load_state_dict(state,strict=False)
            print(f'Initialized satellite refiner: {len(missing)} new parameters, {len(unexpected)} unexpected keys',flush=True)
        else:model.load_state_dict(state)
    groups={}
    for name,param in model.named_parameters():
        if not param.requires_grad:continue
        mul=args.dino_lr if name.startswith('dino.') else args.encoder_lr if name.startswith(('encoder.','base.encoder.')) else 1.
        groups.setdefault(mul,[]).append(param)
    optim=torch.optim.AdamW([{'params':v,'lr':args.lr*k,'multiplier':k} for k,v in groups.items()],lr=args.lr,weight_decay=.01)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    out=Path('weights')/args.name;out.mkdir(parents=True,exist_ok=True)
    (out/'args.json').write_text(json.dumps(vars(args),indent=2))
    model.train();start=time.time();best=-1;running={}
    for step,batch in enumerate(loader,1):
        x,y=batch[:2]
        lr=args.lr*min(1,step/200)*(.03+.97*.5*(1+math.cos(math.pi*step/args.iters)))
        for g in optim.param_groups:g['lr']=lr*g['multiplier']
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
            if args.native_points:
                grid,labels=batch[2].cuda(non_blocking=True),batch[3].cuda(non_blocking=True)
                sampled=F.grid_sample(prob,grid[:,None],align_corners=False)[:,0,0].clamp(1e-5,1-1e-5)
                nbce=-(labels*sampled.log()+(1-labels)*(1-sampled).log()).mean()
                ndice=(1-(2*(sampled*labels).sum(1)+1)/(sampled.sum(1)+labels.sum(1)+1)).mean()
                if args.native_loss=='lovasz':
                    errors=1-(2*labels-1)*torch.logit(sampled)
                    errors,order=errors.sort(dim=1,descending=True)
                    sorted_labels=labels.gather(1,order);total=labels.sum(1,keepdim=True)
                    intersection=total-sorted_labels.cumsum(1);union=total+(1-sorted_labels).cumsum(1)
                    gradient=1-intersection/union.clamp(min=1)
                    gradient=torch.cat([gradient[:,:1],gradient[:,1:]-gradient[:,:-1]],1)
                    ndice=(errors.relu()*gradient).sum(1).mean()
                loss=loss+args.native_weight*(nbce+ndice)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optim.step()
        decay=min(.999,(step+1)/(step+10))
        with torch.no_grad():
            for k,v in model.state_dict().items():
                if v.is_floating_point():ema[k].lerp_(v.detach(),1-decay)
                else:ema[k].copy_(v)
        logged=[('bce',bce),('dice',dice),('quality',qloss)]
        if args.native_points:logged.extend([('native_bce',nbce),('native_dice',ndice)])
        for k,v in logged:running[k]=running.get(k,0.)+float(v.detach())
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
            criterion=score.get('native_iou',score['mean_iou'])
            if criterion>best:
                best=criterion;torch.save({'model':ema,'iteration':step},out/'best.pth')
            model.load_state_dict(current)


if __name__=='__main__':main()
