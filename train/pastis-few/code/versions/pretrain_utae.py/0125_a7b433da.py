"""Self-supervised temporal denoising on all supplied training series."""
import argparse,copy,json,math,os,random,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from utae import UTAE
from features import N_CHANNELS,N_TIME,N_BANDS

class ReconstructionCrops(Dataset):
    def __init__(self,args):
        self.args=args;self.ids=sorted(p.stem for p in Path('/app/cache/raw').glob('*.npy'))
        self.x=[np.load(f'/app/cache/raw/{k}.npy',mmap_mode='r') for k in self.ids]
        self.target=[np.load(Path(args.features_cache)/f'{k}.npy',mmap_mode='r') for k in self.ids]
        meta=json.load(open('/app/data/train/inputs/metadata.json'))
        self.d=[np.array([(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[k]['dates']],np.float32) for k in self.ids]
    def __len__(self):return self.args.steps*self.args.batch
    def __getitem__(self,index):
        rng=np.random.default_rng();i=rng.integers(len(self.ids));size=int(rng.integers(40,97));top,left=rng.integers(0,129-size,2)
        it=np.sort(rng.choice(len(self.x[i]),self.args.dates,replace=False))
        x=self.x[i][it,:,top:top+size,left:left+size].astype(np.float32);dates=self.d[i][it].copy()
        target=self.target[i][:,top:top+size,left:left+size].astype(np.float32)
        k=rng.integers(4);x=np.rot90(x,k,axes=(2,3));target=np.rot90(target,k,axes=(1,2))
        if rng.random()<.5:x=x[:,:,:,::-1];target=target[:,:,::-1]
        x=torch.from_numpy(x.copy());target=torch.from_numpy(target.copy())
        x=F.interpolate(x,size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)
        target=F.interpolate(target[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
        return x,torch.from_numpy(dates),target

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=40000);ap.add_argument('--batch',type=int,default=12);ap.add_argument('--crop',type=int,default=48)
    ap.add_argument('--dates',type=int,default=16);ap.add_argument('--width',type=int,default=48);ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',default='weights/utae_pretrain.pt')
    ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--seed',type=int,default=9);ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--features-cache',default='/app/cache/features');ap.add_argument('--init',default='')
    ap.add_argument('--model',default='utae')
    ap.add_argument('--population-norm',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    data=ReconstructionCrops(args);loader=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    from networks import build_model
    cfg=dict(type=args.model,width=args.width,n_outputs=N_CHANNELS,population_norm=args.population_norm);model=build_model(cfg).to(args.device)
    if args.init:model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=False)['model'])
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01);out=Path(args.out);started=time.time();acc=0
    for step,(x,dates,y) in enumerate(loader,1):
        model.train();x=x.to(args.device,non_blocking=True);dates=dates.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True)
        # Mask whole spectral bands and small spatial blocks, then reconstruct the season.
        if random.random()<.8:
            keep=(torch.rand(len(x),1,14,1,1,device=x.device)>.15)
            x=x*keep
        x=x+torch.randn(len(x),args.dates,14,1,1,device=x.device)*.06
        lr=args.lr*(.03+.97*.5*(1+math.cos(math.pi*step/args.steps)))*min(1.,step/300.)
        for pg in opt.param_groups:pg['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(x,dates)
            loss=F.smooth_l1_loss(pred,y,beta=.2)
            p=pred.view(len(x),N_TIME,N_BANDS,args.crop,args.crop);target=y.view_as(p)
            loss=loss+.25*F.smooth_l1_loss(p[:,1:]-p[:,:-1],target[:,1:]-target[:,:-1],beta=.1)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.999,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=loss.item()
        if step%200==0:print(json.dumps(dict(step=step,loss=round(acc/200,5),seconds=round(time.time()-started,1))),flush=True);acc=0
        if step%2000==0 or step==args.steps:
            tmp=str(out)+'.tmp';torch.save(dict(model=ema.state_dict(),config=cfg,step=step,args=vars(args)),tmp);os.replace(tmp,out)
        if step>=args.steps:break

if __name__=='__main__':main()
