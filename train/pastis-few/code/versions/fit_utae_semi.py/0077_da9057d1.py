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
        self.x=[np.load(f'/app/cache/raw/{k}.npy',mmap_mode='r') for k in self.ids]
        meta=json.load(open('/app/data/train/inputs/metadata.json'))
        self.dates=[np.array([(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[k]['dates']],np.float32) for k in self.ids]
    def __getitem__(self,idx):
        rng=np.random.default_rng()
        if rng.random()<.35:
            opts=self.locations[rng.integers(19)]
            if len(opts):i,loc=opts[rng.integers(len(opts))];cy,cx=loc[rng.integers(len(loc))]
            else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        size=int(rng.integers(48,113));top=int(np.clip(cy-rng.integers(size//4,size*3//4),0,128-size));left=int(np.clip(cx-rng.integers(size//4,size*3//4),0,128-size))
        it=np.sort(rng.choice(len(self.x[i]),self.args.dates,replace=False))
        x=self.x[i][it,:,top:top+size,left:left+size].astype(np.float32)
        jitter=0. if getattr(self.args,'online',0.) else self.args.jitter
        dates=self.dates[i][it].copy()+rng.uniform(-jitter,jitter)
        prob=self.probs[i][:,top:top+size,left:left+size].astype(np.float32)
        k=rng.integers(4);x=np.rot90(x,k,axes=(2,3));prob=np.rot90(prob,k,axes=(1,2))
        if rng.random()<.5:x=x[:,:,:,::-1];prob=prob[:,:,::-1]
        x=torch.from_numpy(x.copy());prob=torch.from_numpy(prob.copy())
        x=F.interpolate(x,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
        prob=F.interpolate(prob[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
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
    args=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    from networks import build_model
    ck=torch.load(args.init,map_location='cpu',weights_only=False);cfg=ck['config'];model=build_model(cfg)
    model.load_state_dict(ck['model'],strict=not cfg.get('partial',False));model=model.to(args.device);ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    data=SeriesCrops(args);unlab=RawUnlabelled(args)
    dl=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    ul=DataLoader(unlab,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    weight=torch.tensor(np.clip((data.counts.mean()/np.maximum(data.counts,1))**args.weight_power,.25,4),device=args.device,dtype=torch.float32)
    online_scale=torch.tensor((data.counts.mean()/np.maximum(data.counts,1))**args.online_balance,device=args.device,dtype=torch.float32)
    groups=model.optimizer_groups() if hasattr(model,'optimizer_groups') else model.parameters()
    opt=torch.optim.AdamW(groups,lr=args.lr,weight_decay=.01);out=Path(args.out);start=time.time();acc=np.zeros(3)
    for step,((x,dates,y),(u,udates,prob)) in enumerate(zip(dl,ul),1):
        model.train();x=x.to(args.device,non_blocking=True);dates=dates.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True)
        u=u.to(args.device,non_blocking=True);udates=udates.to(args.device,non_blocking=True);prob=prob.to(args.device,non_blocking=True)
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
            logits=model(x,dates);pred=model(u,udates)
            sup=F.cross_entropy(logits,y,weight=weight,ignore_index=19,label_smoothing=.02)+.4*dice_loss(logits,y)
            upweight=(prob*weight[None,:,None,None]).sum(1)
            un=((-(prob*F.log_softmax(pred.float(),1)).sum(1))*valid*conf*upweight).sum()/(valid*upweight).sum().clamp_min(1.)
            loss=sup+args.unsup*min(1.,step/500)*un
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.997,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):
                if p.requires_grad:ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=np.array([sup.item(),un.item(),valid.float().mean().item()])
        if step%100==0:print(json.dumps(dict(step=step,sup=round(acc[0]/100,4),unsup=round(acc[1]/100,4),valid=round(acc[2]/100,3),seconds=round(time.time()-start,1))),flush=True);acc*=0
        if step%1000==0 or step==args.steps:
            state=ema.trained_state_dict() if hasattr(ema,'trained_state_dict') else ema.state_dict()
            tmp=str(out)+'.tmp';torch.save(dict(model=state,config=cfg,step=step,args=vars(args)),tmp);os.replace(tmp,out)
            if args.keep_checkpoints:
                import shutil
                shutil.copy(out,out.with_name(out.stem+f'_s{step}.pt'))
        if step>=args.steps:break

if __name__=='__main__':main()
