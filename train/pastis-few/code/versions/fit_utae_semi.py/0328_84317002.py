import argparse,copy,json,math,os,random,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from fit import dice_loss
from fit_utae import SeriesCrops
from fit_semi import UnlabelledCrops
from utae import UTAE

class RawUnlabelled(UnlabelledCrops):
    def __init__(self,args):
        super().__init__(args)
        raw_dir=Path(args.adapt_cache)/'raw' if getattr(args,'adapt_cache','') else Path('/app/cache/raw')
        self.x=[np.load(raw_dir/f'{k}.npy',mmap_mode='r') for k in self.ids]
        meta=json.load(open(Path(args.adapt_cache)/'metadata.json' if getattr(args,'adapt_cache','') else '/app/data/train/inputs/metadata.json'))
        self.dates=[np.array([(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[k]['dates']],np.float32) for k in self.ids]
        self.source=SeriesCrops(args) if getattr(args,'classmix',0.) else None
    def __getitem__(self,idx):
        rng=np.random.default_rng(self.args.seed*1000003+idx+500000003 if getattr(self.args,'deterministic_data',False) else None)
        if rng.random()<.35:
            opts=self.locations[rng.integers(19)]
            if len(opts):i,loc=opts[rng.integers(len(opts))];cy,cx=loc[rng.integers(len(loc))]
            else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        size=int(rng.integers(getattr(self.args,'min_crop',48),(getattr(self.args,'max_crop',0) or 112)+1));top=int(np.clip(cy-rng.integers(size//4,size*3//4),0,128-size));left=int(np.clip(cx-rng.integers(size//4,size*3//4),0,128-size))
        it=np.sort(rng.choice(len(self.x[i]),self.args.dates,replace=False)) if self.args.dates else np.arange(len(self.x[i]))
        x=self.x[i][it,:,top:top+size,left:left+size].astype(np.float32)
        jitter=0. if getattr(self.args,'online',0.) else self.args.jitter
        dates=self.dates[i][it].copy()+rng.uniform(-jitter,jitter)
        prob=self.probs[i][:,top:top+size,left:left+size].astype(np.float32)
        k=rng.integers(4);x=np.rot90(x,k,axes=(2,3));prob=np.rot90(prob,k,axes=(1,2))
        if rng.random()<.5:x=x[:,:,:,::-1];prob=prob[:,:,::-1]
        x=torch.from_numpy(x.copy());prob=torch.from_numpy(prob.copy())
        x=F.interpolate(x,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
        prob=F.interpolate(prob[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
        if self.source is not None and rng.random()<self.args.classmix:
            c=int(rng.integers(1,19));opts=self.source.locations[c]
            j,loc=opts[rng.integers(len(opts))];sy,sx=loc[rng.integers(len(loc))]
            sz=int(rng.integers(32,97));sy=int(np.clip(sy-sz//2,0,128-sz));sx=int(np.clip(sx-sz//2,0,128-sz))
            jt=np.abs(self.source.d[j][:,None]-dates[None]).argmin(0)
            source=torch.from_numpy(self.source.x[j][jt,:,sy:sy+sz,sx:sx+sz].astype(np.float32))
            mask=torch.from_numpy((self.source.y[j][sy:sy+sz,sx:sx+sz]==c).copy())[None,None].float()
            source=F.interpolate(source,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
            mask=F.interpolate(mask,size=(self.args.crop,self.args.crop),mode='nearest')[0,0].bool()
            k=int(rng.integers(4));source=source.rot90(k,(-2,-1));mask=mask.rot90(k,(-2,-1))
            if rng.random()<.5:source=source.flip(-1);mask=mask.flip(-1)
            x=torch.where(mask[None,None],source,x)
            target=torch.zeros_like(prob);target[c]=1
            prob=torch.where(mask[None],target,prob)
        spectral=.04 if getattr(self.args,'online',0.) else self.args.spectral
        x=x*(torch.randn(1,14,1,1)*spectral+1)+torch.randn(1,14,1,1)*spectral*.5
        return x,torch.from_numpy(dates),prob

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--init',default='weights/utae0.pt');ap.add_argument('--out',default='weights/utae_semi0.pt')
    ap.add_argument('--pseudo',default='/app/pseudo/neural1');ap.add_argument('--cache',default='/app/cache/features');ap.add_argument('--labels',default='/app/data/train/labels');ap.add_argument('--dino',default='')
    ap.add_argument('--steps',type=int,default=8000);ap.add_argument('--batch',type=int,default=6);ap.add_argument('--crop',type=int,default=64);ap.add_argument('--dates',type=int,default=24)
    ap.add_argument('--lr',type=float,default=.0003);ap.add_argument('--seed',type=int,default=31);ap.add_argument('--device',default='cuda:2')
    ap.add_argument('--unsup',type=float,default=1.);ap.add_argument('--threshold',type=float,default=.65);ap.add_argument('--temperature',type=float,default=.7)
    ap.add_argument('--weight-power',type=float,default=.25);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--augment',type=int,default=1)
    ap.add_argument('--jitter',type=float,default=10);ap.add_argument('--spectral',type=float,default=.1)
    ap.add_argument('--cutmix',type=float,default=0.)
    ap.add_argument('--keep-checkpoints',action='store_true')
    ap.add_argument('--online',type=float,default=0.);ap.add_argument('--online-balance',type=float,default=.2)
    ap.add_argument('--classmix',type=float,default=0.);ap.add_argument('--min-crop',type=int,default=48)
    ap.add_argument('--max-crop',type=int,default=0)
    ap.add_argument('--unsup-dice',type=float,default=0.)
    ap.add_argument('--reconstruction',type=float,default=0.);ap.add_argument('--features-cache',default='/app/cache/features2')
    ap.add_argument('--physical',type=float,default=0.)
    ap.add_argument('--time-warp',type=float,default=0.)
    ap.add_argument('--lovasz',type=float,default=0.)
    ap.add_argument('--contrastive',type=float,default=0.)
    ap.add_argument('--uniform-lr',action='store_true')
    ap.add_argument('--anchor-pack',default='');ap.add_argument('--adapt-cache',default='')
    ap.add_argument('--deterministic-data',action='store_true');ap.add_argument('--quiet-loss',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    if args.adapt_cache:
        args.cache=str(Path(args.adapt_cache)/'raw');args.pseudo=str(Path(args.adapt_cache)/'probs')
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    from networks import build_model
    ck=torch.load(args.init,map_location='cpu',weights_only=False);cfg=ck['config'];model=build_model(cfg)
    model.load_state_dict(ck['model'],strict=not cfg.get('partial',False));model=model.to(args.device);ema=copy.deepcopy(model).eval()
    group_classes=getattr(model,'group_classes',None)
    if group_classes:args.focus_classes=group_classes
    for p in ema.parameters():p.requires_grad_(False)
    data=SeriesCrops(args);unlab=RawUnlabelled(args)
    from series_batch import collate_series
    dl=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True,collate_fn=collate_series)
    ul=DataLoader(unlab,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True,collate_fn=collate_series)
    import itertools
    reconstruction_batches=itertools.repeat(None)
    if args.reconstruction:
        from pretrain_utae import ReconstructionCrops
        reconstruction_batches=DataLoader(ReconstructionCrops(args),batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    weight=torch.tensor(np.clip((data.counts.mean()/np.maximum(data.counts,1))**args.weight_power,.25,4),device=args.device,dtype=torch.float32)
    online_scale=torch.tensor((data.counts.mean()/np.maximum(data.counts,1))**args.online_balance,device=args.device,dtype=torch.float32)
    groups=model.optimizer_groups() if hasattr(model,'optimizer_groups') and not args.uniform_lr else model.parameters()
    opt=torch.optim.AdamW(groups,lr=args.lr,weight_decay=.01);out=Path(args.out);start=time.time();acc=np.zeros(3)
    for step,((x,dates,y),(u,udates,prob),recon) in enumerate(zip(dl,ul,reconstruction_batches),1):
        model.train();x=x.to(args.device,non_blocking=True);dates=dates.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True)
        u=u.to(args.device,non_blocking=True);udates=udates.to(args.device,non_blocking=True);prob=prob.to(args.device,non_blocking=True)
        if args.physical:
            from raw_augment import physical_augment
            x=physical_augment(x,args.physical);u=physical_augment(u,args.physical)
        if args.time_warp:
            def warp(d):
                scale=torch.empty(len(d),1,device=d.device).uniform_(1-args.time_warp,1+args.time_warp)
                return torch.where(d>=-1000,(d-210)*scale+210,d)
            dates,udates=warp(dates),warp(udates)
        if args.online:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                op=ema(u,udates).float().softmax(1)*online_scale[None,:,None,None]
                op=op/op.sum(1,keepdim=True)
            rate=args.online*min(1.,step/2000)
            prob=prob*(1-rate)+op*rate
            u=u*(torch.randn(len(u),1,14,1,1,device=u.device)*.08+1)+torch.randn(len(u),1,14,1,1,device=u.device)*.04
            udates=udates+torch.empty(len(u),1,device=u.device).uniform_(-args.jitter,args.jitter)
        conf,plabel=prob.max(1);valid=conf>args.threshold
        prob=prob**(1/args.temperature);prob=prob/prob.sum(1,keepdim=True)
        lr=args.lr*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))*min(1.,step/100.)
        for pg in opt.param_groups:pg['lr']=lr*pg.get('scale',1.)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if args.contrastive:
                logits,lf=model(x,dates,return_features=True);pred,uf=model(u,udates,return_features=True)
            else:logits=model(x,dates);pred=model(u,udates)
            loss_y=y;loss_weight=weight
            if group_classes:
                loss_y=torch.full_like(y,19)
                for local,c in enumerate(group_classes):loss_y[y==c]=local
                logits=logits[:,group_classes];pred=pred[:,group_classes];loss_weight=weight[group_classes]
                family=prob[:,group_classes].sum(1,keepdim=True)
                valid=valid & (family[:,0]>.8)
                prob=prob[:,group_classes]/family.clamp_min(1e-8)
            if group_classes:
                cross_entropy=F.cross_entropy(logits,loss_y,weight=loss_weight,ignore_index=19,label_smoothing=.02) if (loss_y!=19).any() else logits.sum()*0
            else:cross_entropy=F.cross_entropy(logits,loss_y,weight=loss_weight,ignore_index=19,label_smoothing=.02)
            sup=cross_entropy+.4*dice_loss(logits,loss_y)
            if args.lovasz:
                from lovasz import lovasz_softmax
                sup=sup+args.lovasz*lovasz_softmax(logits,loss_y)
            upweight=(prob*loss_weight[None,:,None,None]).sum(1)
            un=((-(prob*F.log_softmax(pred.float(),1)).sum(1))*valid*conf*upweight).sum()/(valid*upweight).sum().clamp_min(1.)
            if args.unsup_dice:
                hard=prob.argmax(1).masked_fill(~valid,19)
                un=un+args.unsup_dice*dice_loss(pred,hard)
            loss=sup+args.unsup*min(1.,step/500)*un
            if args.contrastive:loss=loss+args.contrastive*model.contrast_loss(lf,y,uf,plabel,conf)
            if recon is not None:
                rx,rd,ry=[z.to(args.device,non_blocking=True) for z in recon]
                rx=rx*(torch.rand(len(rx),1,14,1,1,device=rx.device)>.1)
                rp=model.reconstruct(rx,rd)
                rl=F.smooth_l1_loss(rp,ry,beta=.2)
                rp=rp.reshape(len(rx),27,14,args.crop,args.crop);ry=ry.reshape_as(rp)
                rl=rl+.25*F.smooth_l1_loss(rp[:,1:]-rp[:,:-1],ry[:,1:]-ry[:,:-1],beta=.1)
                loss=loss+args.reconstruction*rl
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.997,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):
                if p.requires_grad:ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=np.array([sup.item(),un.item(),valid.float().mean().item()])
        if step%100==0:
            report=dict(step=step,seconds=round(time.time()-start,1))
            if not args.quiet_loss:report.update(sup=round(acc[0]/100,4),unsup=round(acc[1]/100,4),valid=round(acc[2]/100,3))
            print(json.dumps(report),flush=True);acc*=0
        if step%1000==0 or step==args.steps:
            state=ema.trained_state_dict() if hasattr(ema,'trained_state_dict') else ema.state_dict()
            tmp=str(out)+'.tmp';torch.save(dict(model=state,config=cfg,step=step,args=vars(args)),tmp);os.replace(tmp,out)
            if args.keep_checkpoints:
                import shutil
                shutil.copy(out,out.with_name(out.stem+f'_s{step}.pt'))
        if step>=args.steps:break

if __name__=='__main__':main()
