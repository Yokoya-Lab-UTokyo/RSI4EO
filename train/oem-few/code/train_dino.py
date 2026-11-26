import random
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oem_model import Segmenter
from oem_data import Crops


def lovasz_loss(logits, y):
    # A coarse probability grid keeps the IoU surrogate affordable on large crops.
    probs=F.interpolate(logits.float(),scale_factor=.25,mode='bilinear',align_corners=False).softmax(1)
    target=F.interpolate(y[:,None].float(),size=probs.shape[-2:],mode='nearest')[:,0].long()
    valid=target.flatten()!=255
    target=target.flatten()[valid]
    probs=probs.permute(0,2,3,1).reshape(-1,8)[valid]
    losses=[]
    for c in range(8):
        foreground=(target==c).float()
        if not foreground.any(): continue
        errors=(foreground-probs[:,c]).abs()
        errors,order=errors.sort(descending=True)
        foreground=foreground[order]
        count=foreground.sum()
        intersection=count-foreground.cumsum(0)
        union=count+(1-foreground).cumsum(0)
        gradient=1-intersection/union
        gradient=torch.cat([gradient[:1],gradient[1:]-gradient[:-1]])
        losses.append(torch.dot(errors,gradient))
    return torch.stack(losses).mean() if losses else logits.sum()*0


def loss_fn(logits,y,weights,lovasz=0.):
    valid=y!=255
    ce=F.cross_entropy(logits.float(),y,weight=weights,ignore_index=255,reduction='none')
    ce=ce.sum()/weights[y[valid]].sum().clamp_min(1.)
    probs=logits.float().softmax(1)
    mask=(y!=255).unsqueeze(1)
    onehot=F.one_hot(y.clamp(0,7),8).permute(0,3,1,2)*mask
    inter=(probs*onehot).sum((0,2,3))
    denom=(probs*mask+onehot).sum((0,2,3))
    dice=1-((2*inter+1)/(denom+1)).mean()
    loss=ce+.5*dice
    if lovasz: loss=loss+lovasz*lovasz_loss(logits,y)
    return loss


def distillation_loss(logits, probabilities):
    mass=probabilities.sum(1,keepdim=True)
    target=probabilities/mass.clamp_min(1e-8)
    confidence=target.amax(1).square()*(mass[:,0]>0)
    divergence=(target*(target.clamp_min(1e-8).log()-logits.float().log_softmax(1))).sum(1)
    return (divergence*confidence).sum()/confidence.sum().clamp_min(1.)


@torch.no_grad()
def bootstrap_prototypes(model,crop,seed):
    data=Crops(crop,128,seed,balanced=1.)
    loader=DataLoader(data,batch_size=8,num_workers=8)
    bank=[[] for _ in range(8)]
    model.eval()
    for x,y,_ in loader:
        x=x.cuda();y=y.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16): f=model.encode(x)[-1]
        label=F.one_hot(y.clamp(0,7),8).permute(0,3,1,2).float()*(y!=255)[:,None]
        pooled=F.adaptive_avg_pool2d(label,f.shape[-2:])
        purity,classes=pooled.max(1)
        features=F.normalize(f.float(),dim=1).permute(0,2,3,1)
        for c in range(8):
            vectors=features[(classes==c)&(purity>.75)]
            if len(vectors): bank[c].append(vectors[torch.randperm(len(vectors),device='cuda')[:256]])
    centers=[]
    for c in range(8):
        vectors=torch.cat(bank[c])
        k=model.decoder.prototypes.shape[1]
        centroid=vectors[torch.randperm(len(vectors),device='cuda')[:k]].clone()
        for iteration in range(30):
            labels=(vectors@centroid.T).argmax(1)
            sums=torch.zeros_like(centroid).index_add_(0,labels,vectors)
            centroid=torch.where((sums.norm(dim=1)>1e-6)[:,None],F.normalize(sums,dim=1),centroid)
        centers.append(centroid)
        print('Prototype initialization class',c+1,'patches',len(vectors),flush=True)
    model.decoder.prototypes.copy_(torch.stack(centers))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backbone',default='dinov3')
    ap.add_argument('--adaptation',default='frozen',choices=['frozen','lora','last'])
    ap.add_argument('--adapt-from',type=int,default=12)
    ap.add_argument('--rank',type=int,default=8)
    ap.add_argument('--dim',type=int,default=128)
    ap.add_argument('--no-detail',action='store_true')
    ap.add_argument('--decoder',default='dense',choices=['dense','pyramid','pixel','linear','linear_last','prototype'])
    ap.add_argument('--iters',type=int,default=2500)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--crop',type=int,default=512)
    ap.add_argument('--lr',type=float,default=.0005)
    ap.add_argument('--encoder-lr',type=float,default=.0001)
    ap.add_argument('--aug',type=float,default=1.)
    ap.add_argument('--rotate',type=float,default=0.)
    ap.add_argument('--scale-min',type=float,default=.65)
    ap.add_argument('--scale-max',type=float,default=1.7)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out',required=True)
    ap.add_argument('--resume')
    ap.add_argument('--save-every',type=int,default=500)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--pseudo')
    ap.add_argument('--pseudo-prob',type=float,default=.5)
    ap.add_argument('--pseudo-weight',type=float,default=.7)
    ap.add_argument('--pseudo-balanced',type=float,default=0.)
    ap.add_argument('--style')
    ap.add_argument('--cutmix',type=float,default=.25)
    ap.add_argument('--ema',type=float,default=.995)
    ap.add_argument('--lovasz',type=float,default=0.)
    ap.add_argument('--online-threshold',type=float,default=0.)
    ap.add_argument('--online-warmup',type=int,default=200)
    ap.add_argument('--online-mode',choices=['replace','fill'],default='replace')
    ap.add_argument('--freeze-encoder',action='store_true',help='Freeze and retain an already fine-tuned encoder.')
    ap.add_argument('--context-size',type=int,default=504)
    ap.add_argument('--detach-context',action='store_true')
    ap.add_argument('--classmix',type=float,default=0.)
    ap.add_argument('--distill-weight',type=float,default=0.)
    ap.add_argument('--save-all',action='store_true')
    ap.add_argument('--stop-at',type=int,default=0,help='Stop after this step (0: run all iterations).')
    args=ap.parse_args()
    scene=args.backbone=='dinov2_scene'
    if args.distill_weight:assert args.pseudo and not args.online_threshold and not scene
    if scene:assert args.classmix==0 and args.rotate==0, 'Scene inputs require matching crop geometry.'
    torch.set_num_threads(6)
    random.seed(args.seed);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    model=Segmenter(args.backbone,args.adaptation,args.dim,not args.no_detail,args.rank,args.adapt_from,args.decoder,context_size=args.context_size,context_grad=not args.detach_context).cuda()
    if args.resume:
        ckpt=torch.load(args.resume,map_location='cpu',weights_only=False)
        incompatible=model.load_state_dict(ckpt['model'],strict=False)
        print('Loaded trained parameters; pretrained parameters supplied locally:',len(incompatible.missing_keys),'unexpected:',incompatible.unexpected_keys,flush=True)
    elif args.decoder=='prototype':
        bootstrap_prototypes(model,args.crop,args.seed)
    if args.freeze_encoder:
        model.encoder.requires_grad_(False)
        if hasattr(model,'encoder_aux'):model.encoder_aux.requires_grad_(False)
        model.frozen_inherited=True
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    ema={n:p.detach().clone() for n,p in model.state_dict().items() if not n.startswith(('encoder.','encoder_aux.')) or n in trainable or args.backbone=='resnet101' or args.freeze_encoder or (args.backbone=='d2_cnn' and n.startswith('encoder_aux.'))}
    teacher=None
    if args.online_threshold:
        assert args.pseudo, 'Online refinement needs the initial pseudo-label pool.'
        teacher=copy.deepcopy(model).requires_grad_(False).eval()
        teacher_state=teacher.state_dict()
        # These references make the usual EMA update also update the teacher.
        ema={name:teacher_state[name] for name in ema}
    optim=torch.optim.AdamW([
        {'params':[p for n,p in trainable.items() if n.startswith(('encoder.','encoder_aux.'))], 'lr':args.encoder_lr, 'base_lr':args.encoder_lr},
        {'params':[p for n,p in trainable.items() if not n.startswith(('encoder.','encoder_aux.'))], 'lr':args.lr, 'base_lr':args.lr},
    ],weight_decay=.01)
    dataset=Crops(args.crop,args.iters*args.batch,args.seed,(args.scale_min,args.scale_max),args.aug,pseudo=args.pseudo,pseudo_prob=args.pseudo_prob,style=args.style,pseudo_balanced=args.pseudo_balanced,rotate=args.rotate,return_weak=teacher is not None,return_context=scene,context_size=args.context_size,soft_pseudo=bool(args.distill_weight))
    loader=DataLoader(dataset,batch_size=args.batch,num_workers=args.workers,pin_memory=True,drop_last=True,persistent_workers=True)
    weights=torch.tensor([1.5,.8,1.,1.15,.85,1.3,1.,1.],device='cuda')
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    start=time.time();model.train();running=[]
    print(json.dumps(vars(args)),flush=True)
    print('Parameters:',sum(p.numel() for p in trainable.values()),flush=True)
    for step,batch_data in enumerate(loader,1):
        x,y,ispseudo=batch_data[:3]
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
        soft_target=batch_data[-1].cuda(non_blocking=True) if args.distill_weight else None
        context=boxes=None
        if scene:
            context=batch_data[-2].cuda(non_blocking=True);boxes=batch_data[-1].cuda(non_blocking=True)
        if teacher is not None and step>args.online_warmup and ispseudo.any():
            weak=batch_data[3][ispseudo].cuda(non_blocking=True)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                if scene:teacher_logits=teacher(weak,context[ispseudo],boxes[ispseudo])
                else:teacher_logits=teacher(weak)
                confidence,online_target=teacher_logits.float().softmax(1).max(1)
            pseudo_indices=ispseudo.cuda()
            replace=confidence>=args.online_threshold
            if args.online_mode=='fill':replace=replace&(y[pseudo_indices]==255)
            y[pseudo_indices]=torch.where(replace,online_target,y[pseudo_indices])
        if args.pseudo and args.classmix and ispseudo.any() and not ispseudo.all():
            labeled=torch.where(~ispseudo)[0].tolist()
            for pi in torch.where(ispseudo)[0].tolist():
                if np.random.rand()<args.classmix:
                    li=int(np.random.choice(labeled))
                    classes=y[li].unique();classes=classes[classes!=255]
                    if len(classes):
                        chosen=classes[torch.randperm(len(classes),device='cuda')[:max(1,len(classes)//2)]]
                        mask=(y[li,None]==chosen[:,None,None]).any(0)
                        x[pi]=torch.where(mask[None],x[li],x[pi])
                        y[pi]=torch.where(mask,y[li],y[pi])
                        if soft_target is not None:
                            known=F.one_hot(y[li].clamp(0,7),8).permute(2,0,1).float()
                            soft_target[pi]=torch.where(mask[None],known,soft_target[pi])
        if np.random.rand()<args.cutmix and not args.pseudo:
            order=torch.randperm(len(x),device='cuda')
            cy,cx=np.random.randint(0,args.crop,2);r=np.random.randint(args.crop//8,args.crop//2)
            ya,yb=max(0,cy-r),min(args.crop,cy+r);xa,xb=max(0,cx-r),min(args.crop,cx+r)
            x[:,:,ya:yb,xa:xb]=x[order,:,ya:yb,xa:xb]
            y[:,ya:yb,xa:xb]=y[order,ya:yb,xa:xb]
        warm=min(1.,step/100)
        sched=(.1+.9*(1-step/args.iters)**.9)*warm
        for pg in optim.param_groups: pg['lr']=pg['base_lr']*sched
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x,context,boxes) if scene else model(x)
            if args.pseudo and ispseudo.any() and not ispseudo.all():
                ispseudo=ispseudo.cuda()
                loss=loss_fn(logits[~ispseudo],y[~ispseudo],weights,args.lovasz)+args.pseudo_weight*loss_fn(logits[ispseudo],y[ispseudo],weights,args.lovasz)
            else:
                loss=loss_fn(logits,y,weights,args.lovasz)
            if soft_target is not None and ispseudo.any():
                pseudo_indices=ispseudo.to(device='cuda')
                loss=loss+args.pseudo_weight*args.distill_weight*distillation_loss(logits[pseudo_indices],soft_target[pseudo_indices])
        loss.backward()
        grad=nn.utils.clip_grad_norm_(trainable.values(),5.)
        optim.step()
        with torch.no_grad():
            decay=min(args.ema,1-1/(step+1))
            for name,p in model.state_dict().items():
                if name in ema:
                    if p.dtype.is_floating_point: ema[name].lerp_(p,1-decay)
                    else: ema[name].copy_(p)
        running.append(loss.item())
        if step%25==0 or step==1:
            print(json.dumps(dict(step=step,loss=round(float(np.mean(running)),4),grad=round(float(grad),3),lr=optim.param_groups[-1]['lr'],elapsed=round(time.time()-start,1))),flush=True)
            running=[]
        if step%args.save_every==0 or step==args.iters:
            payload={'config':model.config,'model':{n:p.cpu() for n,p in ema.items()},'step':step,'args':vars(args)}
            temp=str(out)+'.tmp';torch.save(payload,temp);os.replace(temp,out)
            if args.save_all or step==args.iters or step in [500,1000,2000]:
                snapshot=out.with_name(out.stem+f'_s{step}.pt')
                torch.save(payload,str(snapshot)+'.tmp');os.replace(str(snapshot)+'.tmp',snapshot)
            raw={'config':model.config,'model':model.compact_state(),'step':step,'args':vars(args)}
            torch.save(raw,out.with_name(out.stem+'_raw.pt'))
            print('saved',str(out),flush=True)
        if args.stop_at and step>=args.stop_at:break
    print('Finished',time.time()-start,flush=True)


if __name__=='__main__': main()
