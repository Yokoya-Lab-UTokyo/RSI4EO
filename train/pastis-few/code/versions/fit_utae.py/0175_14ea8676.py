import argparse,copy,json,math,os,random,time
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from utae import UTAE,prepare_raw
from fit import dice_loss

class SeriesCrops(Dataset):
    def __init__(self,args):
        self.args=args
        if getattr(args,'anchor_pack',''):
            records=torch.load(args.anchor_pack,map_location='cpu',weights_only=False)
            self.ids=[r['id'] for r in records];self.x=[r['x'].numpy() for r in records]
            self.y=[r['y'].numpy() for r in records];self.d=[r['dates'].numpy() for r in records]
        else:
            self.ids=sorted(p.stem for p in Path('/app/data/train/labels').glob('*.png'))
            meta=json.load(open('/app/data/train/inputs/metadata.json'))
            self.x=[prepare_raw(np.load(f'/app/data/train/inputs/S2_{k}.npy')) for k in self.ids]
            self.y=[np.array(Image.open(f'/app/data/train/labels/{k}.png')) for k in self.ids]
            self.d=[np.array([(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[k]['dates']],np.float32) for k in self.ids]
        self.locations=[[] for _ in range(19)]
        for i,y in enumerate(self.y):
            for c in range(19):
                xy=np.argwhere(y==c)
                if len(xy):self.locations[c].append((i,xy))
        self.counts=np.bincount(np.concatenate([y.ravel() for y in self.y]),minlength=20)[:19]
    def __len__(self):return self.args.steps*self.args.batch
    def __getitem__(self,idx):
        rng=np.random.default_rng(self.args.seed*1000003+idx if getattr(self.args,'deterministic_data',False) else None)
        if rng.random()<.65:
            c=int(rng.choice(getattr(self.args,'focus_classes',None) or range(19)));opts=self.locations[c];i,loc=opts[rng.integers(len(opts))];cy,cx=loc[rng.integers(len(loc))]
        else:i=rng.integers(20);cy,cx=rng.integers(0,128,2)
        size=int(rng.integers(getattr(self.args,'min_crop',48),(getattr(self.args,'max_crop',0) or 104)+1));top=int(np.clip(cy-rng.integers(size//4,size*3//4),0,128-size));left=int(np.clip(cx-rng.integers(size//4,size*3//4),0,128-size))
        it=np.sort(rng.choice(len(self.x[i]),self.args.dates,replace=False)) if self.args.dates else np.arange(len(self.x[i]))
        x=self.x[i][it,:,top:top+size,left:left+size].astype(np.float32)
        dates=self.d[i][it].copy()+rng.uniform(-self.args.jitter,self.args.jitter)
        y=self.y[i][top:top+size,left:left+size].copy().astype(np.int64)
        k=rng.integers(4);x=np.rot90(x,k,axes=(2,3));y=np.rot90(y,k)
        if rng.random()<.5:x=x[:,:,:,::-1];y=y[:,::-1]
        x=torch.from_numpy(x.copy());y=torch.from_numpy(y.copy())
        x=F.interpolate(x,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
        y=F.interpolate(y[None,None].float(),size=(self.args.crop,self.args.crop),mode='nearest')[0,0].long()
        if rng.random()<getattr(self.args,'cutmix',0.):
            candidates=[j for j,k in enumerate(self.ids) if k[0]==self.ids[i][0]]
            j=int(rng.choice(candidates));ss=int(rng.integers(48,105));ty,tx=rng.integers(0,129-ss,2)
            other=torch.from_numpy(self.x[j][it,:,ty:ty+ss,tx:tx+ss].astype(np.float32))
            oy=torch.from_numpy(self.y[j][ty:ty+ss,tx:tx+ss].astype(np.int64))
            other=F.interpolate(other,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
            oy=F.interpolate(oy[None,None].float(),size=(self.args.crop,self.args.crop),mode='nearest')[0,0].long()
            cut=int(rng.integers(self.args.crop//3,self.args.crop*3//4));py,px=rng.integers(0,self.args.crop-cut+1,2)
            x[:,:,py:py+cut,px:px+cut]=other[:,:,py:py+cut,px:px+cut]
            y[py:py+cut,px:px+cut]=oy[py:py+cut,px:px+cut]
        x=x*(torch.randn(1,14,1,1)*self.args.spectral+1)+torch.randn(1,14,1,1)*self.args.spectral*.5
        return x,torch.from_numpy(dates),y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=6000);ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--crop',type=int,default=64);ap.add_argument('--dates',type=int,default=24);ap.add_argument('--width',type=int,default=32)
    ap.add_argument('--seed',type=int,default=5);ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--device',default='cuda:2')
    ap.add_argument('--out',default='weights/utae0.pt');ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--jitter',type=float,default=7);ap.add_argument('--spectral',type=float,default=.06);ap.add_argument('--weight-power',type=float,default=.3)
    ap.add_argument('--dice',type=float,default=.4);ap.add_argument('--init',default='')
    ap.add_argument('--cutmix',type=float,default=0.);ap.add_argument('--keep-checkpoints',action='store_true')
    ap.add_argument('--backbone-lr',type=float,default=1.)
    ap.add_argument('--model',default='utae');ap.add_argument('--cosine',action='store_true')
    ap.add_argument('--population-norm',action='store_true');ap.add_argument('--freeze-bn',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4);random.seed(args.seed);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    data=SeriesCrops(args);dl=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    from networks import build_model
    config=dict(type=args.model,width=args.width,cosine=args.cosine,population_norm=args.population_norm)
    model=build_model(config).to(args.device)
    if args.init:
        state=torch.load(args.init,map_location='cpu',weights_only=False)['model']
        state={k:v for k,v in state.items() if k in model.state_dict() and v.shape==model.state_dict()[k].shape}
        model.load_state_dict(state,strict=False)
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    weight=torch.tensor(np.clip((data.counts.mean()/np.maximum(data.counts,1))**args.weight_power,.3,3),device=args.device,dtype=torch.float32)
    head=[p for n,p in model.named_parameters() if n.startswith('head.')]
    body=[p for n,p in model.named_parameters() if not n.startswith('head.')]
    opt=torch.optim.AdamW([{'params':head,'scale':1.},{'params':body,'scale':args.backbone_lr}],lr=args.lr,weight_decay=.01);out=Path(args.out);out.parent.mkdir(exist_ok=True)
    started=time.time();acc=0
    for step,(x,dates,y) in enumerate(dl,1):
        model.train();x=x.to(args.device,non_blocking=True);dates=dates.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True)
        if args.freeze_bn:
            for m in model.modules():
                if isinstance(m,torch.nn.BatchNorm2d):m.eval()
        lr=args.lr*(.05+.95*.5*(1+math.cos(math.pi*step/args.steps)))*min(1.,step/100.)
        for pg in opt.param_groups:pg['lr']=lr*pg.get('scale',1.)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x,dates)
            loss=F.cross_entropy(logits,y,weight=weight,ignore_index=19,label_smoothing=.02)+args.dice*dice_loss(logits,y)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        with torch.no_grad():
            decay=min(.995,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=loss.item()
        if step%100==0:print(json.dumps(dict(step=step,loss=round(acc/100,4),seconds=round(time.time()-started,1))),flush=True);acc=0
        if step%1000==0 or step==args.steps:
            tmp=str(out)+'.tmp';torch.save(dict(model=ema.state_dict(),config=config,step=step,args=vars(args)),tmp);os.replace(tmp,out)
            if args.keep_checkpoints:
                import shutil
                shutil.copy(out,out.with_name(out.stem+f'_s{step}.pt'))
        if step>=args.steps:break

if __name__=='__main__':main()
