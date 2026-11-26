"""Supervised stereo training on provided labels only; each invocation must be timeout-capped."""
import os,sys,argparse,json,time,math,random,copy,signal
from pathlib import Path
import numpy as np
import cv2
import tifffile
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from stereo_aligned_dinov2 import StereoAlignedDinoV2 as Stereo

cv2.setNumThreads(0)
ALIGN=json.load(open(Path(__file__).parent/'training_alignment.json'))

class Pairs(Dataset):
    def __init__(self,root,ids,crop=(320,640),augment=True,padded_shift=False):
        self.root=Path(root);self.ids=ids;self.crop=crop;self.augment=augment;self.padded_shift=padded_shift
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        name=self.ids[i]+'.tif'
        l=tifffile.imread(self.root/'inputs/left'/name).astype(np.float32)
        r=tifffile.imread(self.root/'inputs/right'/name).astype(np.float32)
        d=tifffile.imread(self.root/'labels'/name).astype(np.float32)
        if self.augment:
            good=(d>=-128)&(d<64)
            d[good]+=ALIGN[self.ids[i]]['offset']
            d[~good]=-999
        # Per-image normalization is identical at training and inference.
        l=np.clip((l-l.mean())/max(l.std(),1e-6),-6,6)
        r=np.clip((r-r.mean())/max(r.std(),1e-6),-6,6)
        oh,ow=l.shape;scale=1.;flipped=False;x=xr=y=0
        if self.augment:
            # Moderate isotropic resize increases the range of feature scales.
            if random.random()<.35:
                h,w=l.shape;scale=random.uniform(max(.8,self.crop[0]/h,self.crop[1]/w),1.2);sz=(round(w*scale),round(h*scale))
                l=cv2.resize(l,sz,interpolation=cv2.INTER_LINEAR);r=cv2.resize(r,sz,interpolation=cv2.INTER_LINEAR)
                d=cv2.resize(d,sz,interpolation=cv2.INTER_NEAREST)*scale
            h,w=l.shape;ch,cw=self.crop
            y=random.randint(0,h-ch);x=random.randint(0,w-cw)
            # Independent horizontal right crop gives an exact disparity shift.
            shift=random.randint(-24,24) if random.random()<.25 else 0
            if self.padded_shift:
                xr=x+shift;delta=shift;r=np.pad(r,((0,0),(24,24)),mode='edge');r=r[y:y+ch,xr+24:xr+24+cw]
            else:
                xr=max(0,min(w-cw,x+shift));delta=xr-x;r=r[y:y+ch,xr:xr+cw]
            l=l[y:y+ch,x:x+cw];d=d[y:y+ch,x:x+cw].copy()
            good=d>-500;d[good]+=delta
            if random.random()<.5:l=l[::-1];r=r[::-1];d=d[::-1];flipped=True
            # Exposure, residual calibration error and sensor noise.
            gain=random.uniform(.9,1.1);bias=random.uniform(-.1,.1)
            l=l*gain+bias;r=r*gain+bias
            if random.random()<.7:r=r*random.uniform(.85,1.15)+random.uniform(-.15,.15)
            if random.random()<.15:
                l=cv2.GaussianBlur(l,(3,3),random.uniform(.3,.8))
            if random.random()<.15:r=cv2.GaussianBlur(r,(3,3),random.uniform(.3,.8))
            if random.random()<.15:
                r=r+np.random.normal(0,random.uniform(.01,.04),r.shape).astype(np.float32)
        dh,dw=l.shape[0]//16,l.shape[1]//16
        # Sample frozen full-image embeddings into exactly the crop's coordinate frame.
        if self.augment:
            sh,sw=h/oh,w/ow
            gy=((torch.arange(dh,dtype=torch.float32)+.5)*16+y)/(oh*sh)*2-1
            gx=((torch.arange(dw,dtype=torch.float32)+.5)*16+x)/(ow*sw)*2-1
            gr=((torch.arange(dw,dtype=torch.float32)+.5)*16+xr)/(ow*sw)*2-1
        else:
            gy=(torch.arange(dh,dtype=torch.float32)+.5)/dh*2-1
            gx=(torch.arange(dw,dtype=torch.float32)+.5)/dw*2-1;gr=gx
        if flipped:gy=gy.flip(0)
        ds=[]
        for side,xx in [('left',gx),('right',gr)]:
            z=torch.from_numpy(np.load('/app/dinov2_cache/'+side+'/'+self.ids[i]+'.npy').astype(np.float32))
            yy,xx=torch.meshgrid(gy,xx,indexing='ij')
            z=F.grid_sample(z[None],torch.stack([xx,yy],-1)[None],align_corners=False,padding_mode='border')[0]
            ds.append(z.to(torch.float16))
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0) for a in (l,r,d))+tuple(ds)

def loss_fn(out,gt,ce_weight=.15):
    valid=(gt>=-160)&(gt<96)&torch.isfinite(gt)
    den=valid.sum().clamp_min(1)
    target=torch.where(valid,gt,torch.zeros_like(gt))
    loss=gt.new_zeros(())
    for p,w in zip(out['preds'],[.25,.4,.6,1.]):
        error=F.smooth_l1_loss(p.float(),target,reduction='none',beta=1.)
        loss+=w*(error*valid).sum()/den
    logits=out['logits'].float()
    # Interpolated categorical supervision avoids a blurred soft-argmin distribution.
    tg=F.interpolate(target,size=logits.shape[-2:],mode='nearest')[:,0]/4+40
    vg=F.interpolate(valid.float(),size=logits.shape[-2:],mode='nearest')[:,0]*(tg>=0)*(tg<=63)
    lo=tg.floor().long().clamp(0,63);hi=(lo+1).clamp(0,63);frac=(tg-lo).clamp(0,1)
    logp=logits.log_softmax(1)
    ce=-(1-frac)*logp.gather(1,lo[:,None]).squeeze(1)-frac*logp.gather(1,hi[:,None]).squeeze(1)
    loss+=ce_weight*(ce*vg).sum()/vg.sum().clamp_min(1)
    with torch.no_grad():
        err=(out['preds'][-1].float()-target).abs()
        epe=(err*valid).sum()/den;d1=((err>3)*valid).sum()/den
    return loss,epe,d1

@torch.inference_mode()
def validate(model,loader,device):
    model.eval();s=torch.zeros(6,device=device,dtype=torch.float64)
    for l,r,d,dl,dr in loader:
        l,r,d,dl,dr=[x.to(device,non_blocking=True) for x in (l,r,d,dl,dr)]
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(l,r,dl,dr)
        ok=(d>=-128)&(d<64);res=p.float()-d;er=res.abs();bias=res[ok].median();ec=(res-bias).abs();s+=torch.stack([ok.sum(),((er>3)&ok).sum(),(er*ok).sum(),((er>1)&ok).sum(),((ec>3)&ok).sum(),(ec*ok).sum()])
    if dist.is_initialized():dist.all_reduce(s)
    return dict(d1=(s[1]/s[0]).item(),epe=(s[2]/s[0]).item(),bad1=(s[3]/s[0]).item(),score=(1-s[1]/s[0]).item(),offset_free_d1=(s[4]/s[0]).item(),offset_free_epe=(s[5]/s[0]).item())

def save(path,model,optimizer,step,args,ema=None):
    state={'model':model.state_dict(),'config':model.config,'kind':'aligned_dinov2','step':step,'args':vars(args)}
    if ema is not None:state['ema']=ema.state_dict()
    # Keep resume state separate: inference artifacts stay compact and self-contained.
    tmp=str(path)+'.tmp';torch.save(state,tmp);os.replace(tmp,path)
    tmp=str(path)+'.optim.tmp';torch.save({'optim':optimizer.state_dict(),'step':step},tmp);os.replace(tmp,str(path)+'.optim')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--city-balance',action='store_true',default=True);ap.add_argument('--freeze-bn',action='store_true');ap.add_argument('--padded-shift',action='store_true')
    ap.add_argument('--data',default='/app/data/train');ap.add_argument('--out',default='weights/stereo_a.pt')
    ap.add_argument('--steps',type=int,default=15000);ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--crop',type=int,nargs=2,default=[320,640]);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--min-lr',type=float,default=.00004)
    ap.add_argument('--channels',type=int,default=24);ap.add_argument('--backbone',default='resnet34')
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--resume');ap.add_argument('--restart',action='store_true')
    ap.add_argument('--all-data',action='store_true');ap.add_argument('--no-ema',action='store_true')
    ap.add_argument('--val-every',type=int,default=1000);ap.add_argument('--save-every',type=int,default=250)
    ap.add_argument('--max-seconds',type=int,default=14000);ap.add_argument('--ce',type=float,default=.15)
    args=ap.parse_args()
    rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(4);torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    random.seed(args.seed+rank);np.random.seed(args.seed+rank);torch.manual_seed(args.seed+rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    root=Path(args.data);ids=sorted(p.stem for p in (root/'labels').glob('*.tif'))
    val_ids=json.load(open(Path(__file__).parent/'local_val.json'))
    trainids=ids if args.all_data else [i for i in ids if i not in val_ids]
    if args.city_balance:
        cities=json.load(open(root/'cities.json'));trainids=[i for i in trainids for _ in range(5 if cities[i]=='Shaoguan' else (2 if cities[i]=='Kunming' else 1))]
    ds=Pairs(args.data,trainids,tuple(args.crop),padded_shift=args.padded_shift);sampler=DistributedSampler(ds,shuffle=True,seed=args.seed) if world>1 else None
    loader=DataLoader(ds,batch_size=args.batch,sampler=sampler,shuffle=sampler is None,num_workers=args.workers,pin_memory=True,drop_last=True,persistent_workers=args.workers>0)
    val=Pairs(args.data,val_ids[rank::world],augment=False)
    vl=DataLoader(val,batch_size=1,num_workers=2,pin_memory=True)
    model=Stereo(backbone=args.backbone,channels=args.channels).to(device)
    step=0
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=False)
        if ck.get('kind')!='aligned_dinov2':
            state=model.state_dict()
            for key,value in ck['model'].items():
                if key in state and state[key].shape==value.shape:state[key]=value
                elif key=='features.out.0.0.weight':
                    state[key].zero_();state[key][:,:64]=value
            auxiliary=torch.load('weights/eval_dino_late.pt',map_location='cpu',weights_only=False)['model']
            for key,value in auxiliary.items():
                if key.startswith(('features.dino_proj.','features.dino8.','features.dino4.')) and key in state:state[key]=value
            model.load_state_dict(state)
        else:model.load_state_dict(ck['model'])
        step=0 if args.restart else ck['step']
    ema=None if args.no_ema else copy.deepcopy(model).eval().requires_grad_(False)
    if ema is not None and args.resume and 'ema' in ck and ck.get('kind')=='aligned_dinov2':ema.load_state_dict(ck['ema'])
    params=[{'params':p,'lr':args.lr*(.5 if n.startswith('features.layer') or n.startswith('features.stem') else 1.),'mult':.5 if n.startswith('features.layer') or n.startswith('features.stem') else 1.} for n,p in model.named_parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-4,eps=1e-8)
    if args.resume and not args.restart and Path(args.resume+'.optim').exists():optimizer.load_state_dict(torch.load(args.resume+'.optim',map_location=device,weights_only=False)['optim'])
    raw=model
    if world>1:model=DDP(model,device_ids=[local],find_unused_parameters=False,broadcast_buffers=True)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    logfile=out.with_suffix('.jsonl');started=time.time();epoch=0;best=1.;records=[]
    if rank==0:print(json.dumps({'start':vars(args),'world':world,'parameters':sum(p.numel() for p in raw.parameters())}),flush=True)
    stopped=False
    while step<args.steps and not stopped:
        if sampler:sampler.set_epoch(epoch)
        model.train()
        if args.freeze_bn:
            for module in raw.modules():
                if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
        for l,r,d,dl,dr in loader:
            if step>=args.steps:break
            l,r,d,dl,dr=[x.to(device,non_blocking=True) for x in (l,r,d,dl,dr)]
            t=min(1,max(step/max(1,args.steps),(time.time()-started)/args.max_seconds));lr=args.min_lr+(args.lr-args.min_lr)*.5*(1+math.cos(math.pi*t))
            lr*=min(1,(step+1)/100)
            for group in optimizer.param_groups:group['lr']=lr*group['mult']
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(l,r,dl,dr)
            loss,epe,d1=loss_fn(outputs,d,args.ce)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
            step+=1
            if ema is not None:
                decay=min(.999,1-1/(step+1))
                with torch.no_grad():
                    for ep,p in zip(ema.parameters(),raw.parameters()):ep.lerp_(p,1-decay)
                    # BN buffers from the live model have the right training distribution.
                    for eb,b in zip(ema.buffers(),raw.buffers()):eb.copy_(b)
            records.append([loss.item(),epe.item(),d1.item()])
            if step%25==0 and rank==0:
                av=np.mean(records,0);records=[]
                item={'step':step,'epoch':epoch,'loss':round(float(av[0]),4),'epe':round(float(av[1]),4),'d1':round(float(av[2]),4),'lr':lr,'seconds':round(time.time()-started,1)}
                print(json.dumps(item),flush=True)
                with open(logfile,'a') as f:f.write(json.dumps(item)+'\n')
            elif step%25==0:records=[]
            if step%args.save_every==0:
                if rank==0:save(out,raw,optimizer,step,args,ema)
                if world>1:dist.barrier()
            if args.val_every and step%args.val_every==0:
                metrics=validate(raw,vl,device)
                if rank==0:
                    item={'step':step,'validation':metrics,'seconds':round(time.time()-started,1)};print(json.dumps(item),flush=True)
                    with open(logfile,'a') as f:f.write(json.dumps(item)+'\n')
                    if metrics['offset_free_d1']<best:
                        best=metrics['offset_free_d1'];save(out.with_name(out.stem+'_best.pt'),raw,optimizer,step,args,ema)
                model.train()
                if args.freeze_bn:
                    for module in raw.modules():
                        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
            # Synchronize stopping decisions at coarse intervals to avoid rank drift.
            if step%25==0:
                stop=torch.tensor(int(time.time()-started>args.max_seconds),device=device)
                if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
                if stop.item():stopped=True;break
        epoch+=1
    if rank==0:save(out,raw,optimizer,step,args,ema);print('TRAINING COMPLETE',step,round(time.time()-started,1),flush=True)
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
