"""Train one nowcasting network (single GPU).

The cosine learning-rate schedule follows --steps; training ends at --stop-step. Unless --all-data is
set, the EMA weights are scored on the fixed local holdout days (split.json, part of the training
events) every --val-every steps and at the last step; the best-scoring EMA weights are kept in
<out>_best.pt. --export saves EMA or raw weights at given steps for later stages. A full checkpoint
is written every --save-every steps so an interrupted stage can continue with --resume.
"""
import os,sys,time,math,json,argparse,copy,signal,random
from pathlib import Path
import torch
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader,DistributedSampler,Subset
from torch.nn.parallel import DistributedDataParallel as DDP
from nowcast import Nowcaster,build_model,loss_function,probabilities_to_vil,THRESHOLDS
from radar_data import RadarDataset


def save_atomic(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)

@torch.inference_mode()
def validate(model,loader,device,max_batches=20,lead_start=0,lead_end=12,threshold_start=0):
    model.eval()
    counts=torch.zeros(3,12,6,device=device,dtype=torch.float64)
    mse=torch.zeros(2,device=device,dtype=torch.float64)
    hist=torch.zeros(6,2,256,device=device,dtype=torch.int64)
    for j,(x,y,f) in enumerate(loader):
        if j>=max_batches:break
        x=x.to(device,non_blocking=True).float()/255;y=y.to(device,non_blocking=True).float()/255;f=f.to(device,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):l,m,_=model(x,f)
        probs=l.float().sigmoid()
        pred=probabilities_to_vil(probs)
        pp=(probs[...,::4,::4]*255).round().long()
        gt=(y[:,:,None,::4,::4]>=torch.tensor(THRESHOLDS,device=device).view(1,1,6,1,1)/255).long()
        pp=pp[:,lead_start:lead_end];gt=gt[:,lead_start:lead_end]
        offsets=torch.arange(6,device=device).view(1,1,6,1,1)*512
        hist+=torch.bincount((offsets+gt*256+pp).flatten(),minlength=6*512).reshape(6,2,256)
        for k,t in enumerate(THRESHOLDS):
            p=pred>=t;g=y>=t/255
            counts[0,:,k]+=(p&g).sum((0,2,3));counts[1,:,k]+=p.sum((0,2,3));counts[2,:,k]+=g.sum((0,2,3))
        mse[0]+=(m.float()-y).square().sum();mse[1]+=y.numel()
    if dist.is_initialized():dist.all_reduce(counts);dist.all_reduce(mse);dist.all_reduce(hist)
    c=counts[:,lead_start:lead_end].sum(1)
    csi=c[0]/(c[1]+c[2]-c[0]).clamp_min(1)
    model.train()
    tp=hist[:,1].flip(-1).cumsum(-1).flip(-1).float()
    fp=hist[:,0].flip(-1).cumsum(-1).flip(-1).float()
    pos=hist[:,1].sum(-1,keepdim=True)
    calibrated=tp/(pos+fp).clamp_min(1)
    best,cut=calibrated.max(-1)
    return {'csi_m':csi[threshold_start:].mean().item(),'csi':csi.tolist(),'mse':(mse[0]/mse[1]).item(),'calibrated_csi_m':best[threshold_start:].mean().item(),'cutoffs':(cut/255).tolist()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='weights/prob_a.pt');ap.add_argument('--width',type=int,default=48)
    ap.add_argument('--blocks',type=int,default=2);ap.add_argument('--no-motion',action='store_true')
    ap.add_argument('--steps',type=int,default=20000);ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--save-every',type=int,default=500)
    ap.add_argument('--val-every',type=int,default=1000);ap.add_argument('--val-batches',type=int,default=16)
    ap.add_argument('--resume');ap.add_argument('--init')
    ap.add_argument('--stop-step',type=int,default=0,help='last step to train (default: --steps); the learning-rate schedule still follows --steps')
    ap.add_argument('--export',action='append',default=[],help='KIND:STEP:PATH with KIND ema or raw; saves those weights at that step')
    ap.add_argument('--compile',action='store_true');ap.add_argument('--dice',type=float,default=.6)
    ap.add_argument('--temporal-channels',type=int,default=0)
    ap.add_argument('--loss-mode',choices=['original','temporal','balanced','csi'],default='original')
    ap.add_argument('--sampling',choices=['uniform','intense','summer'],default='uniform')
    ap.add_argument('--augment-scale',action='store_true')
    ap.add_argument('--aligned',action='store_true')
    ap.add_argument('--temporal-downsample',type=int,default=1)
    ap.add_argument('--global-blocks',type=int,default=0)
    ap.add_argument('--global-positions',action='store_true')
    ap.add_argument('--history-attention',type=int,default=0)
    ap.add_argument('--architecture',choices=['unet','advective','simvp','wide','wide_simvp'],default='unet')
    ap.add_argument('--widen-factor',type=int,default=2)
    ap.add_argument('--widen-noise',type=float,default=.001)
    ap.add_argument('--widen-noise-mode',choices=['gaussian','balanced'],default='gaussian')
    ap.add_argument('--dropout',type=float,default=0.)
    ap.add_argument('--decoder',type=int,default=32)
    ap.add_argument('--advective-extrapolation',action='store_true')
    ap.add_argument('--lead-start',type=int,default=0)
    ap.add_argument('--lead-end',type=int,default=12)
    ap.add_argument('--threshold-start',type=int,default=0,choices=range(6))
    ap.add_argument('--all-data',action='store_true',help='Train on all provided events, including the local holdout days; no local scoring.')
    ap.add_argument('--ema',type=float,default=.999);ap.add_argument('--data',default='/app/data/train')
    args=ap.parse_args()
    assert 0<=args.dropout<1 and (args.dropout==0 or args.architecture=='wide')
    rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(4)
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    deterministic=os.environ.get('TRAIN_DETERMINISTIC','1')=='1'
    torch.backends.cudnn.benchmark=not deterministic;torch.backends.cudnn.deterministic=deterministic
    torch.backends.cuda.matmul.allow_tf32=True
    if world>1:dist.init_process_group('nccl')
    random.seed(args.seed);np.random.seed(args.seed)
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    if args.architecture=='wide_simvp':
        model=build_model({'architecture':'wide_simvp','width':args.width,'factor':args.widen_factor,'history_attention':args.history_attention})
    elif args.architecture=='wide':
        model=build_model({'architecture':'wide','width':args.width,'factor':args.widen_factor,'motion':not args.no_motion,'blocks':args.blocks,'aligned':args.aligned,'global_blocks':args.global_blocks,'global_positions':args.global_positions,'dropout':args.dropout})
    elif args.architecture=='simvp':
        model=build_model({'architecture':'simvp','width':args.width,'history_attention':args.history_attention})
    elif args.architecture=='advective':
        model=build_model({'architecture':'advective','width':args.width,'decoder':args.decoder,'input_extrapolation':args.advective_extrapolation})
    else:
        model=Nowcaster(args.width,not args.no_motion,args.blocks,temporal_channels=args.temporal_channels,aligned=args.aligned,temporal_downsample=args.temporal_downsample,global_blocks=args.global_blocks,global_positions=args.global_positions)
    model=model.to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    startstep=0
    if args.resume or args.init:
        ck=torch.load(args.resume or args.init,map_location='cpu',weights_only=False)
        state=ck['model']
        if args.init and args.architecture=='wide_simvp' and ck['config'].get('architecture')!='wide_simvp':
            from wide_simvp_model import expanded_sim_state_dict
            state=expanded_sim_state_dict(state,model,noise=args.widen_noise)
        if args.init and args.architecture=='wide' and ck['config'].get('architecture','unet')!='wide':
            from wide_model import expanded_state_dict
            state=expanded_state_dict(state,model,noise=args.widen_noise,noise_mode=args.widen_noise_mode)
        if args.init and args.architecture=='advective' and ck['config'].get('architecture','unet')!='advective':
            allowed=('stem.','enc.','down.','attn.')
            state={k:v for k,v in state.items() if k.startswith(allowed)}
            old=state['stem.0.weight'];w=torch.zeros_like(model.stem[0].weight,device='cpu')
            if args.advective_extrapolation:w[:,:old.shape[1]]=old
            else:w[:,:52]=old[:,:52];w[:,-2:]=old[:,-2:]
            state['stem.0.weight']=w
        if args.init and state['stem.0.weight'].shape != model.stem[0].weight.shape:
            w=torch.zeros_like(model.stem[0].weight,device='cpu')
            w[:,:state['stem.0.weight'].shape[1]]=state['stem.0.weight']
            state['stem.0.weight']=w
        model.load_state_dict(state,strict=not bool(args.init))
        if args.resume:opt.load_state_dict(ck['optimizer']);startstep=ck['step']
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    if args.resume and 'ema' in ck:ema.load_state_dict(ck['ema'])
    raw=model
    if args.compile:model=torch.compile(model)
    if world>1:model=DDP(model,device_ids=[local],broadcast_buffers=False)
    ds=RadarDataset(data=args.data,length=(args.steps+1)*args.batch*world,seed=args.seed,motion=not args.no_motion,sampling=args.sampling,augment_scale=args.augment_scale,all_data=args.all_data)
    if startstep:ds=Subset(ds,range(startstep*args.batch*world,len(ds)))
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=False)
    dl=DataLoader(ds,batch_size=args.batch,sampler=sampler,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0,drop_last=True,prefetch_factor=2 if args.workers else None)
    val=RadarDataset('val',data=args.data,motion=not args.no_motion)
    indices=[int(e*3+j) for e in np.unique(np.linspace(0,len(val.events)-1,min(162,len(val.events))).astype(int)) for j in range(3)]
    val=Subset(val,indices)
    vs=DistributedSampler(val,num_replicas=world,rank=rank,shuffle=False)
    vl=DataLoader(val,batch_size=8,sampler=vs,num_workers=4,pin_memory=True)
    stop_step=args.stop_step or args.steps
    exports=[]
    for item in args.export:
        kind,at,path=item.split(':',2);assert kind in ('ema','raw');exports.append((kind,int(at),path))
    stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    begun=time.monotonic();best=-1
    best_path=str(Path(args.out).with_name(Path(args.out).stem+'_best.pt'))
    if args.resume and os.path.exists(best_path):
        m=torch.load(best_path,map_location='cpu',weights_only=False).get('metrics') or {}
        best=m.get('calibrated_csi_m',m.get('csi_m',-1))
    if rank==0:
        print(json.dumps({'args':vars(args),'parameters':sum(p.numel() for p in raw.parameters()),'world':world}),flush=True)
        Path(args.out).parent.mkdir(exist_ok=True,parents=True)
    model.train()
    av=torch.zeros(5,device=device);lasttime=time.monotonic()
    for step,(x,y,flow) in enumerate(dl,start=startstep+1):
        x=x.to(device,non_blocking=True,memory_format=torch.channels_last).float()/255
        y=y.to(device,non_blocking=True).float()/255;flow=flow.to(device,non_blocking=True)
        frac=min(1,step/max(1,args.steps))
        lr=args.lr*min(1,step/200)*(.08+.92*.5*(1+math.cos(math.pi*frac)))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(x,flow)
        if args.lead_start or args.lead_end!=12:
            outputs=tuple(None if z is None else z[:,args.lead_start:args.lead_end] for z in outputs)
            y=y[:,args.lead_start:args.lead_end]
        loss,parts=loss_function(outputs,y,dice_weight=args.dice*min(1,step/500),mode=args.loss_mode,threshold_start=args.threshold_start)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        opt.step()
        with torch.no_grad():
            decay=min(args.ema,1-1/(step+1))
            torch._foreach_lerp_(list(ema.parameters()),list(raw.parameters()),1-decay)
            for a,b in zip(ema.buffers(),raw.buffers()):a.copy_(b)
            av+=torch.cat((loss.detach()[None],parts))
        if step%50==0:
            torch.cuda.synchronize()
            if rank==0:
                elapsed=time.monotonic()-begun
                print(json.dumps({'step':step,'loss':(av/50).tolist(),'lr':lr,'seconds':round(elapsed,1),'steps_per_sec':round(50/(time.monotonic()-lasttime),3),'gpu_gb':round(torch.cuda.max_memory_allocated()/1e9,1)}),flush=True)
            av.zero_();lasttime=time.monotonic()
        flag=torch.tensor(int(stop[0]),device=device)
        if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        finish=bool(flag.item()) or step>=stop_step
        metrics=None
        if (step%args.val_every==0 or finish) and not args.all_data:
            metrics=validate(ema,vl,device,args.val_batches,args.lead_start,args.lead_end,args.threshold_start)
            if rank==0:print(json.dumps({'step':step,'validation':metrics}),flush=True)
        if rank==0:
            for kind,at,path in exports:
                if step==at:
                    save_atomic({'model':(ema if kind=='ema' else raw).state_dict(),'config':raw.config,'step':step},path)
                    print(json.dumps({'step':step,'exported':kind,'path':path}),flush=True)
        if rank==0 and (step%args.save_every==0 or finish):
            ckpt={'model':raw.state_dict(),'ema':ema.state_dict(),'config':raw.config,'optimizer':opt.state_dict(),'step':step,'args':vars(args),'metrics':metrics}
            save_atomic(ckpt,args.out)
            # Compact serving checkpoint is always immediately usable.
            save_atomic({'model':ema.state_dict(),'config':raw.config,'step':step},str(Path(args.out).with_name(Path(args.out).stem+'_ema.pt')))
            if metrics and metrics.get('calibrated_csi_m',metrics['csi_m'])>best:
                best=metrics.get('calibrated_csi_m',metrics['csi_m']);save_atomic({'model':ema.state_dict(),'config':raw.config,'step':step,'metrics':metrics},best_path)
        if finish:break
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
