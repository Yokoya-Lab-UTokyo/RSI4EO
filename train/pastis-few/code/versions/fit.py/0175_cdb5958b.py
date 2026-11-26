import argparse,copy,json,math,os,random,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from features import N_TIME,N_BANDS,N_CHANNELS
from seasonal import SeasonalNet

class Crops(Dataset):
    def __init__(self,args):
        self.args=args
        self.ids=sorted(p.stem for p in Path(args.labels).glob('*.png'))
        self.x=[np.load(Path(args.cache)/f'{k}.npy') for k in self.ids]
        if args.dino:
            for i,k in enumerate(self.ids):
                d=torch.from_numpy(np.load(Path(args.dino)/f'{k}.npy').astype(np.float32))[None]
                d=F.interpolate(d,size=(128,128),mode='bilinear',align_corners=False)[0].numpy()
                self.x[i]=np.concatenate([self.x[i],d],0).astype(np.float16)
        self.y=[np.array(Image.open(Path(args.labels)/f'{k}.png')) for k in self.ids]
        self.locations=[[] for _ in range(19)]
        for i,y in enumerate(self.y):
            for c in range(19):
                xy=np.argwhere(y==c)
                if len(xy):self.locations[c].append((i,xy))
        self.counts=np.bincount(np.concatenate([y.ravel() for y in self.y]),minlength=20)[:19]
    def __len__(self):return self.args.steps*self.args.batch
    def __getitem__(self,idx):
        rng=np.random.default_rng()
        if rng.random()<.65:
            c=rng.integers(19);options=self.locations[c];i,loc=options[rng.integers(len(options))]
            cy,cx=loc[rng.integers(len(loc))]
        else:
            i=rng.integers(len(self.ids));cy,cx=rng.integers(0,128,2)
        size=int(rng.integers(48,113)) if self.args.augment else self.args.crop
        top=int(np.clip(cy-rng.integers(size//4,size*3//4),0,128-size))
        left=int(np.clip(cx-rng.integers(size//4,size*3//4),0,128-size))
        x=self.x[i][:,top:top+size,left:left+size].copy().astype(np.float32)
        y=self.y[i][top:top+size,left:left+size].copy().astype(np.int64)
        k=rng.integers(4);x=np.rot90(x,k,axes=(1,2));y=np.rot90(y,k)
        if rng.random()<.5:x=x[:,:,::-1];y=y[:,::-1]
        x=torch.from_numpy(x.copy());y=torch.from_numpy(y.copy())
        if size!=self.args.crop:
            x=F.interpolate(x[None],size=(self.args.crop,self.args.crop),mode='bilinear',align_corners=False)[0]
            y=F.interpolate(y[None,None].float(),size=(self.args.crop,self.args.crop),mode='nearest')[0,0].long()
        return x,y

def augment(x,strength=1.):
    b,c,h,w=x.shape
    extra=x[:,N_CHANNELS:]
    x=x[:,:N_CHANNELS]
    v=x.view(b,N_TIME,N_BANDS,h,w)
    if random.random()<.8:
        # Small phenological shifts and spectral changes prevent memorizing a parcel.
        shift=torch.empty(b,1,1,1,1,device=x.device).uniform_(-.65,.65)*strength
        prev=torch.cat([v[:,:1],v[:,:-1]],1);nxt=torch.cat([v[:,1:],v[:,-1:]],1)
        v=v*(1-shift.abs())+torch.where(shift<0,prev,nxt)*shift.abs()
    gain=torch.randn(b,1,N_BANDS,1,1,device=x.device)*.06*strength+1
    bias=torch.randn(b,1,N_BANDS,1,1,device=x.device)*.04*strength
    v=v*gain+bias
    if random.random()<.5:
        keep=(torch.rand(b,N_TIME,1,1,1,device=x.device)>.12).float()
        smooth=(torch.cat([v[:,:1],v[:,:-1]],1)+torch.cat([v[:,1:],v[:,-1:]],1))*.5
        v=v*keep+smooth*(1-keep)
    v=v+torch.randn(b,N_TIME,N_BANDS,1,1,device=x.device)*.025*strength
    if extra.shape[1]:
        extra=extra*(torch.randn(b,extra.shape[1],1,1,device=x.device)*.05+1)
        return torch.cat([v.reshape_as(x),extra],1)
    return v.reshape_as(x)

def dice_loss(logits,y):
    p=logits.float().softmax(1)
    valid=(y!=19)
    gt=F.one_hot(y.clamp(0,p.shape[1]-1),p.shape[1]).permute(0,3,1,2)*valid[:,None]
    p=p*valid[:,None]
    inter=(p*gt).sum((0,2,3));den=(p+gt).sum((0,2,3))
    present=gt.sum((0,2,3))>0
    return (1-(2*inter+1)/(den+1))[present].mean() if present.any() else logits.sum()*0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',default='/app/cache/features');ap.add_argument('--labels',default='/app/data/train/labels')
    ap.add_argument('--out',default='weights/seasonal0.pt');ap.add_argument('--steps',type=int,default=4000)
    ap.add_argument('--batch',type=int,default=16);ap.add_argument('--crop',type=int,default=64)
    ap.add_argument('--width',type=int,default=48);ap.add_argument('--pixel',action='store_true')
    ap.add_argument('--augment',type=int,default=1);ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--weight-power',type=float,default=.35);ap.add_argument('--dice',type=float,default=.4)
    ap.add_argument('--dropout',type=float,default=.15);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--init',default='');ap.add_argument('--save-every',type=int,default=1000)
    ap.add_argument('--dino',default='')
    ap.add_argument('--model',default='seasonal');ap.add_argument('--mixup',type=float,default=0.)
    ap.add_argument('--cutmix',type=float,default=0.)
    args=ap.parse_args();torch.set_num_threads(4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    data=Crops(args)
    dl=DataLoader(data,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    cfg=dict(type=args.model,width=args.width,pixel=args.pixel,dropout=args.dropout,in_channels=data.x[0].shape[0],dino=bool(args.dino))
    from pixelnet import PixelNet
    from tcn import TCNNet
    model=(PixelNet(**cfg) if args.model=='pixelnet' else TCNNet(**cfg) if args.model=='tcn' else SeasonalNet(**cfg)).to(args.device)
    if args.init:model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=False)['model'])
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    weight=(data.counts.mean()/np.maximum(data.counts,1))**args.weight_power
    weight=np.clip(weight,.25,4.);weight=torch.tensor(weight,device=args.device,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    started=time.time();acc=0
    def save(path,step):
        tmp=str(path)+'.tmp';torch.save(dict(model=ema.state_dict(),config=cfg,step=step,args=vars(args)),tmp);os.replace(tmp,path)
    for step,(x,y) in enumerate(dl,1):
        model.train();x=x.to(args.device,non_blocking=True);y=y.to(args.device,non_blocking=True)
        x=augment(x) if args.augment else x
        if random.random()<args.cutmix:
            order=torch.randperm(len(x),device=x.device);cut=random.randint(args.crop//3,args.crop*3//4)
            yy=random.randint(0,args.crop-cut);xx=random.randint(0,args.crop-cut)
            x[:,:,yy:yy+cut,xx:xx+cut]=x[order,:,yy:yy+cut,xx:xx+cut]
            y[:,yy:yy+cut,xx:xx+cut]=y[order,yy:yy+cut,xx:xx+cut]
        mix_lam=1.;mix_y=y
        if args.mixup>0 and random.random()<.5:
            mix_lam=np.random.beta(args.mixup,args.mixup)
            order=torch.randperm(len(x),device=x.device)
            x=x*mix_lam+x[order]*(1-mix_lam);mix_y=y[order]
        lr=args.lr*(.05+.95*.5*(1+math.cos(math.pi*step/args.steps)))*min(1.,step/100.)
        for pg in opt.param_groups:pg['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,pixel=model(x,aux=True)
            loss=F.cross_entropy(logits,y,weight=weight,ignore_index=19,label_smoothing=.02)
            if mix_lam!=1.:loss=loss*mix_lam+(1-mix_lam)*F.cross_entropy(logits,mix_y,weight=weight,ignore_index=19,label_smoothing=.02)
            loss=loss+args.dice*dice_loss(logits,y)
            if not args.pixel and args.model!='pixelnet':loss=loss+.25*F.cross_entropy(pixel,y,weight=weight,ignore_index=19)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.995,1-1/(step+1))
            for ep,p in zip(ema.parameters(),model.parameters()):ep.lerp_(p,1-decay)
            for eb,b in zip(ema.buffers(),model.buffers()):eb.copy_(b)
        acc+=loss.item()
        if step%100==0:
            print(json.dumps(dict(step=step,loss=round(acc/100,4),seconds=round(time.time()-started,1),lr=round(lr,7))),flush=True);acc=0
        if step%args.save_every==0 or step==args.steps:
            save(out,step)
            if step==args.steps:save(out.with_name(out.stem+'_final.pt'),step)
        if step>=args.steps:break
    print('finished',str(out),flush=True)

if __name__=='__main__':main()
