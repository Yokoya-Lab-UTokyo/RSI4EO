import os,sys,time,json,math,copy,argparse,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from net import BrightNet
import vrank
from dataset import Crops,Holdout

def dice_loss(p,y,synchronize=False):
    t=F.one_hot(y,p.shape[1]).permute(0,3,1,2).float()
    inter=(p*t).sum((0,2,3));den=(p+t).sum((0,2,3))
    if synchronize and dist.is_initialized() and dist.get_world_size()>1:
        from torch.distributed.nn.functional import all_reduce
        inter,den=all_reduce(torch.stack([inter,den]),op=dist.ReduceOp.SUM).unbind(0)
    if synchronize:inter,den=vrank.global_sums(inter,den)
    return (1-(2*inter+1)/(den+1)).mean()

def objective(out,y,lovasz_weight=0.,dice_weight=.8,damage_weight=0.,global_dice=False):
    logits,loc,aux=out[:3]
    w=torch.tensor([.6,1.,2.,2.],device=y.device)
    ce=F.cross_entropy(logits.float(),y,weight=w)
    dl=dice_loss(logits.float().softmax(1),y,global_dice)
    target=(y>0).float().unsqueeze(1)
    bl=F.binary_cross_entropy_with_logits(loc.float(),target,pos_weight=torch.tensor(2.,device=y.device))
    lp=loc.float().sigmoid();ld=1-(2*(lp*target).sum()+1)/(lp.sum()+target.sum()+1)
    al=F.cross_entropy(aux.float(),y,weight=w)
    loss=ce+dice_weight*dl+.2*bl+.15*ld+.2*al
    if damage_weight:
        damage=F.cross_entropy(logits[:,1:].float(),(y-1).clamp_min(0),weight=w[1:],reduction='none')
        importance=w[y]*(y>0)
        loss=loss+damage_weight*(damage*(y>0)).sum()/importance.sum().clamp_min(1)
    if lovasz_weight:
        from lovasz import lovasz_softmax
        loss=loss+lovasz_weight*lovasz_softmax(logits.float().softmax(1)[:,:,::2,::2],y[:,::2,::2])
    for extra in out[3:]:
        pcl=F.cross_entropy(extra.float(),(y-1).clamp_min(0),reduction='none')
        loss=loss+.1*(pcl*(y>0)).sum()/(y>0).sum().clamp_min(1)
    return loss

def building_objective(out,y,lovasz_weight=.4,dice_weight=.4,global_dice=False):
    logits,loc,aux=out[:3]
    target=(y>0).long()
    def binary_logits(z):
        z=z.float()
        return torch.cat([z[:,:1],torch.logsumexp(z[:,1:],1,keepdim=True)],1)
    binary=binary_logits(logits);coarse=binary_logits(aux)
    weight=torch.tensor([1.,2.],device=y.device)
    loss=F.cross_entropy(binary,target,weight=weight)
    loss=loss+dice_weight*dice_loss(binary.softmax(1),target,global_dice)
    loss=loss+.2*F.cross_entropy(coarse,target,weight=weight)
    loss=loss+.2*F.binary_cross_entropy_with_logits(loc.float(),target[:,None].float(),pos_weight=torch.tensor(2.,device=y.device))
    if lovasz_weight:
        from lovasz import lovasz_softmax
        loss=loss+lovasz_weight*lovasz_softmax(binary.softmax(1)[:,:,::2,::2],target[:,::2,::2])
    return loss

@torch.no_grad()
def validate(model,loader,device,world,building=False):
    nc=2 if building else 4
    model.eval();cm=torch.zeros((nc,nc),dtype=torch.float64,device=device)
    for x,y,e in loader:
        x=x.to(device,non_blocking=True,memory_format=torch.channels_last);y=y.to(device,non_blocking=True);e=e.to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x,e)
        if building:
            p=(torch.logsumexp(logits[:,1:].float(),1)>logits[:,0].float()).long();y=(y>0).long()
        else:p=logits.argmax(1)
        cm+=torch.bincount(nc*y.reshape(-1)+p.reshape(-1),minlength=nc*nc).reshape(nc,nc)
    if world>1:dist.all_reduce(cm)
    iou=cm.diag()/(cm.sum(0)+cm.sum(1)-cm.diag()).clamp_min(1)
    return iou.cpu().tolist(),cm.cpu().tolist()

def save(model,path,args,step,score=None):
    # Atomic writes ensure an interrupted training run cannot damage a working model.
    tmp=str(path)+'.tmp'
    torch.save({'model':model.state_dict(),'config':model.config,'step':step,'args':vars(args),'score':score},tmp)
    os.replace(tmp,path)

@torch.no_grad()
def average_running_statistics(model,world):
    """Pool checkpoint normalization estimates without adding training collectives."""
    if world<=1:return
    buffers=[b for name,b in model.named_buffers() if name.endswith(('running_mean','running_var'))]
    if not buffers:return
    packed=torch.cat([b.flatten().float() for b in buffers])
    dist.all_reduce(packed,op=dist.ReduceOp.SUM);packed.div_(world)
    offset=0
    for buffer in buffers:
        buffer.copy_(packed[offset:offset+buffer.numel()].reshape_as(buffer))
        offset+=buffer.numel()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='dino_a');ap.add_argument('--steps',type=int,default=8000);ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--crop',type=int,default=512);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--lr',type=float,default=.0007)
    ap.add_argument('--dino',type=int,default=1);ap.add_argument('--kind',default='r34');ap.add_argument('--train-dino',type=int,default=6)
    ap.add_argument('--sar-kind');ap.add_argument('--freeze-sar',action='store_true')
    ap.add_argument('--all-data',action='store_true');ap.add_argument('--resume');ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--val-every',type=int,default=1000);ap.add_argument('--max-seconds',type=int,default=13500)
    ap.add_argument('--compile',action='store_true');ap.add_argument('--meta',default='train_meta.json')
    ap.add_argument('--geo',action='store_true');ap.add_argument('--init',help='Transfer compatible weights without requiring identical architecture')
    ap.add_argument('--sar-norm',action='store_true')
    ap.add_argument('--geo-min',type=float,default=.5)
    ap.add_argument('--geo-prior',action='store_true')
    ap.add_argument('--geo-strength',type=float,default=1.);ap.add_argument('--prior-width',type=int,default=128)
    ap.add_argument('--lovasz',type=float,default=0.);ap.add_argument('--dice-weight',type=float,default=.8)
    ap.add_argument('--sar-dino',type=int,default=0)
    ap.add_argument('--damage-weight',type=float,default=0.)
    ap.add_argument('--cross-attn',action='store_true')
    ap.add_argument('--sar-dino-lr-mult',type=float,default=.15)
    ap.add_argument('--dino-version',type=int,default=3,choices=[2,3])
    ap.add_argument('--global-dice',action='store_true')
    ap.add_argument('--building',action='store_true',help='Train an optical-only building-footprint model')
    ap.add_argument('--event-film',action='store_true')
    ap.add_argument('--preserve-coverage',action='store_true')
    ap.add_argument('--sync-bn',action='store_true')
    ap.add_argument('--average-bn',action='store_true')
    args=ap.parse_args()
    rank=int(os.getenv('RANK','0'));local=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
    torch.set_num_threads(4);torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',device_id=device)
    random.seed(args.seed+rank);np.random.seed(args.seed+rank);torch.manual_seed(args.seed+rank)
    vrank.configure_determinism();torch.backends.cuda.matmul.allow_tf32=True
    model=BrightNet(dino=bool(args.dino),kind=args.kind,train_dino=args.train_dino,pretrained=not bool(args.resume or args.init),geo=args.geo,sar_norm=args.sar_norm,geo_min=args.geo_min,geo_prior=args.geo_prior,geo_strength=args.geo_strength,prior_width=args.prior_width,sar_dino=args.sar_dino,cross_attn=args.cross_attn,dino_version=args.dino_version,optical_only=args.building,event_film=args.event_film,sar_kind=args.sar_kind).to(device,memory_format=torch.channels_last)
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);del ck
    if args.init:
        ck=torch.load(args.init,map_location='cpu',weights_only=False)
        missing=model.load_state_dict(ck['model'],strict=False)
        if rank==0:print('Transfer:',missing,flush=True)
        del ck
    if args.geo_prior:
        counts=np.ones((15,3),dtype=np.float64)*1000
        for row in json.load(open(args.meta))['samples']:
            if args.all_data or not row['val']:counts[row['event']]+=np.asarray(row['counts'][1:])
        model.event_damage_logprior.copy_(torch.from_numpy(np.log(counts/counts.sum(1,keepdims=True))).to(device))
    if args.sync_bn and world>1:model=nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if args.freeze_sar:
        if model.sar is None:raise ValueError('Cannot freeze a missing SAR encoder')
        for parameter in model.sar.parameters():parameter.requires_grad=False
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad=False
    groups={(part,decay):[] for part in range(5) for decay in [True,False]}
    for n,p in model.named_parameters():
        if p.requires_grad:
            part=4 if n.startswith('dino_sar.') else 0 if n.startswith('dino.') else 1 if n.startswith(('opt.','sar.')) else 3 if n.startswith(('cross.','cross_geo.','sdproj.','sdgain','sar_aux.','event_film.','modality_gate.')) else 2
            decay=p.ndim>1 and not getattr(p,'_no_weight_decay',False)
            groups[part,decay].append(p)
    optimizer_groups=[]
    for (part,decay),params in groups.items():
        if params:
            scale=[.03,.3,1.,4.,args.sar_dino_lr_mult][part]
            optimizer_groups.append({'params':params,'lr':args.lr*scale,'lr_scale':scale,'weight_decay':.01 if decay else 0.})
    optim=torch.optim.AdamW(optimizer_groups,fused=True)
    if args.compile:model=torch.compile(model)
    raw=model._orig_mod if args.compile else model
    if world>1:model=DDP(model,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True)
    train=Crops(args.meta,crop=args.crop,length=args.steps*args.batch*vrank.WORLD,all_data=args.all_data,seed=args.seed*10000000,geo=args.geo,preserve_coverage=args.preserve_coverage)
    loader=DataLoader(train,batch_sampler=vrank.RankBatchSampler(len(train),args.batch,vrank.WORLD),**vrank.loader_kwargs())
    val=DataLoader(Holdout(args.meta,rank,world,geo=args.geo),batch_size=args.batch,num_workers=3,pin_memory=True)
    path=Path('weights');path.mkdir(exist_ok=True)
    log=Path('logs')/(args.out+'.jsonl');best=-1;started=time.time();model.train()
    if args.freeze_sar:raw.sar.eval()
    eparams=dict(ema.named_parameters());mparams=dict(raw.named_parameters())
    update_names=[n for n,p in mparams.items() if p.requires_grad]
    es=[eparams[n] for n in update_names];ms=[mparams[n] for n in update_names]
    if rank==0:print(json.dumps({'start':vars(args),'trainable':sum(p.numel() for p in raw.parameters() if p.requires_grad),'total':sum(p.numel() for p in raw.parameters())}),flush=True)
    ranks=vrank.Ranks(raw,args.seed,device)
    for step,batches in enumerate(vrank.grouped(loader),1):
        rate=min(1.,step/150)*(.08+.92*.5*(1+math.cos(math.pi*step/args.steps)))
        for g in optim.param_groups:g['lr']=args.lr*g['lr_scale']*rate
        optim.zero_grad(set_to_none=True)
        def compute(x,y,e):
            x=x.to(device,non_blocking=True,memory_format=torch.channels_last);y=y.to(device,non_blocking=True);e=e.to(device,non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(x,e,aux=True)
                loss=building_objective(out,y,args.lovasz,args.dice_weight,args.global_dice) if args.building else objective(out,y,args.lovasz,args.dice_weight,args.damage_weight,args.global_dice)
            return loss
        loss=ranks.step(batches,compute,two_pass=bool(getattr(args,"global_dice",False)))
        nn.utils.clip_grad_norm_(raw.parameters(),5.);optim.step()
        with torch.no_grad():
            decay=min(.998,(1+step)/(10+step))
            torch._foreach_lerp_(es,ms,1-decay)
            for eb,mb in zip(ema.buffers(),raw.buffers()):eb.copy_(mb)
        if step%25==0 or step==1:
            if rank==0:
                entry={'step':step,'loss':round(loss.item(),5),'lr':round(args.lr*rate,7),'elapsed':round(time.time()-started,1)}
                print(json.dumps(entry),flush=True)
                with open(log,'a') as f:f.write(json.dumps(entry)+'\n')
        if step%args.val_every==0 or step==args.steps:
            if args.average_bn:ranks.average_into(ema)
            iou,cm=validate(ema,val,device,world,args.building);score=float(np.mean(iou))
            if rank==0:
                entry={'step':step,'split':'training_probe' if args.all_data else 'holdout','miou':score,'iou':iou,'confusion':cm,'elapsed':round(time.time()-started,1)}
                print(json.dumps(entry),flush=True)
                with open(log,'a') as f:f.write(json.dumps(entry)+'\n')
                save(ema,path/(args.out+'_last.pt'),args,step,score)
                if score>best:best=score;save(ema,path/(args.out+'_best.pt'),args,step,score)
            model.train()
            if args.freeze_sar:raw.sar.eval()
        elif step%500==0 and rank==0:save(ema,path/(args.out+'_last.pt'),args,step)
        if vrank.after_step(step,path,args.out):break
        # An orderly exit saves weights before the outer 4-hour timeout.
        stop_now=False
        if step%25==0:
            stop_flag=torch.tensor(int(vrank.time_up(started,args.max_seconds)),device=device)
            if world>1:dist.all_reduce(stop_flag,op=dist.ReduceOp.MAX)
            stop_now=bool(stop_flag.item())
        if stop_now:
            if rank==0:save(ema,path/(args.out+'_last.pt'),args,step)
            break
    if rank==0:save(raw,path/(args.out+'_raw.pt'),args,step)
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
