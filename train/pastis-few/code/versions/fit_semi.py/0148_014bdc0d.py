import argparse,copy,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from fit import Crops,augment,dice_loss
from features import N_CHANNELS
from seasonal import SeasonalNet
from pixelnet import PixelNet

class UnlabelledCrops(Dataset):
    def __init__(self,args):
        self.args=args
        labelled=set() if getattr(args,'adapt_cache','') else {p.stem for p in Path(args.labels).glob('*.png')}
        self.ids=sorted(p.stem for p in Path(args.pseudo).glob('*.npy') if p.stem not in labelled)
        self.locations=[[] for _ in range(19)]
        self.probs=[]
        for i,k in enumerate(self.ids):
            p=np.load(Path(args.pseudo)/f'{k}.npy');self.probs.append(p)
            y=p.argmax(0);conf=p.max(0)
            for c in range(19):
                xy=np.argwhere((y[::4,::4]==c)&(conf[::4,::4]>.65))*4
                if len(xy):self.locations[c].append((i,xy))
        self.x=[np.load(Path(args.cache)/f'{k}.npy',mmap_mode='r') for k in self.ids]
        self.d=[np.load(Path(args.dino)/f'{k}.npy',mmap_mode='r') for k in self.ids] if args.dino else None
        if not getattr(args,'quiet_loss',False):print('pseudo class patches',[len(p) for p in self.locations],flush=True)
    def __len__(self):return self.args.steps*self.args.batch
    def __getitem__(self,idx):
        rng=np.random.default_rng()
        if rng.random()<.35:
            c=rng.integers(19);opts=self.locations[c]
            if len(opts):i,loc=opts[rng.integers(len(opts))];cy,cx=loc[rng.integers(len(loc))]
            else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        else:i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        size=int(rng.integers(48,113));top=int(np.clip(cy-rng.integers(size//4,size*3//4),0,128-size));left=int(np.clip(cx-rng.integers(size//4,size*3//4),0,128-size))
        x=self.x[i][:,top:top+size,left:left+size].astype(np.float32)
        if self.d:
            d=torch.from_numpy(self.d[i].astype(np.float32))[None]
            d=F.interpolate(d,size=(128,128),mode='bilinear',align_corners=False)[0].numpy()[:,top:top+size,left:left+size]
            x=np.concatenate([x,d])
        prob=self.probs[i][:,top:top+size,left:left+size].astype(np.float32)
        k=rng.integers(4);x=np.rot90(x,k,axes=(1,2));prob=np.rot90(prob,k,axes=(1,2))
        if rng.random()<.5:x=x[:,:,::-1];prob=prob[:,:,::-1]
        x=torch.from_numpy(x.copy());prob=torch.from_numpy(prob.copy())
        x=F.interpolate(x[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
        prob=F.interpolate(prob[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
        return x,prob

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--init',required=True);ap.add_argument('--out',default='weights/semi0.pt')
    ap.add_argument('--pseudo',default='/app/pseudo/v1');ap.add_argument('--cache',default='/app/cache/features');ap.add_argument('--labels',default='/app/data/train/labels');ap.add_argument('--dino',default='')
    ap.add_argument('--steps',type=int,default=6000);ap.add_argument('--batch',type=int,default=12);ap.add_argument('--crop',type=int,default=64)
    ap.add_argument('--lr',type=float,default=.0003);ap.add_argument('--seed',type=int,default=31);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--unsup',type=float,default=1.);ap.add_argument('--threshold',type=float,default=.65);ap.add_argument('--temperature',type=float,default=.7)
    ap.add_argument('--weight-power',type=float,default=.25);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--augment',type=int,default=1)
    ap.add_argument('--cutmix',type=float,default=0.);ap.add_argument('--keep-checkpoints',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    ck=torch.load(args.init,map_location='cpu',weights_only=False);cfg=ck['config']
    if cfg.get('dino') and not args.dino:args.dino='/app/cache/dino2' if cfg.get('dino')=='v2' else '/app/cache/dino'
    from tcn import TCNNet
    model=PixelNet(**cfg) if cfg.get('type')=='pixelnet' else TCNNet(**cfg) if cfg.get('type')=='tcn' else SeasonalNet(**cfg)
    model.load_state_dict(ck['model']);model=model.to(args.device);ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    data=Crops(args);unlab=UnlabelledCrops(args)
    dl=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    ul=DataLoader(unlab,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    weight=torch.tensor(np.clip((data.counts.mean()/np.maximum(data.counts,1))**args.weight_power,.25,4),device=args.device,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01);out=Path(args.out);start=time.time();acc=np.zeros(3)
    for step,((x,y),(u,prob)) in enumerate(zip(dl,ul),1):
        model.train();x=x.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True);u=u.to(args.device,non_blocking=True);prob=prob.to(args.device,non_blocking=True)
        conf,plabel=prob.max(1);valid=conf>args.threshold
        prob=prob**(1/args.temperature);prob=prob/prob.sum(1,keepdim=True)
        u=augment(u,strength=1.5);x=augment(x)
        if random.random()<args.cutmix:
            order=torch.randperm(len(x),device=x.device);cut=random.randint(args.crop//3,args.crop*3//4);yy=random.randrange(args.crop-cut+1);xx=random.randrange(args.crop-cut+1)
            x[:,:,yy:yy+cut,xx:xx+cut]=x[order,:,yy:yy+cut,xx:xx+cut]
            y[:,yy:yy+cut,xx:xx+cut]=y[order,yy:yy+cut,xx:xx+cut]
        if random.random()<.5:
            order=torch.randperm(len(u),device=u.device);cut=args.crop//2;yy=random.randrange(args.crop-cut+1);xx=random.randrange(args.crop-cut+1)
            u[:,:,yy:yy+cut,xx:xx+cut]=u[order,:,yy:yy+cut,xx:xx+cut]
            prob[:,:,yy:yy+cut,xx:xx+cut]=prob[order,:,yy:yy+cut,xx:xx+cut]
            valid[:,yy:yy+cut,xx:xx+cut]=valid[order,yy:yy+cut,xx:xx+cut]
            conf[:,yy:yy+cut,xx:xx+cut]=conf[order,yy:yy+cut,xx:xx+cut]
        lr=args.lr*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))*min(1.,step/100.)
        for pg in opt.param_groups:pg['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,aux=model(x,aux=True);pred=model(u)
            sup=F.cross_entropy(logits,y,weight=weight,ignore_index=19,label_smoothing=.02)+.4*dice_loss(logits,y)
            if cfg.get('type')!='pixelnet':sup=sup+.25*F.cross_entropy(aux,y,weight=weight,ignore_index=19)
            upweight=(prob*weight[None,:,None,None]).sum(1)
            un=((-(prob*F.log_softmax(pred.float(),1)).sum(1))*valid*conf*upweight).sum()/(valid*upweight).sum().clamp_min(1.)
            loss=sup+args.unsup*min(1.,step/500)*un
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.997,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=np.array([sup.item(),un.item(),valid.float().mean().item()])
        if step%100==0:print(json.dumps(dict(step=step,sup=round(acc[0]/100,4),unsup=round(acc[1]/100,4),valid=round(acc[2]/100,3),seconds=round(time.time()-start,1))),flush=True);acc*=0
        if step%1000==0 or step==args.steps:
            tmp=str(out)+'.tmp';torch.save(dict(model=ema.state_dict(),config=cfg,step=step,args=vars(args)),tmp);os.replace(tmp,out)
            if args.keep_checkpoints:
                import shutil
                shutil.copy(out,out.with_name(out.stem+f'_s{step}.pt'))
        if step>=args.steps:break

if __name__=='__main__':main()
