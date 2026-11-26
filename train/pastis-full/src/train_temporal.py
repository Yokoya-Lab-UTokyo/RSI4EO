import os,json,time,math,argparse,random,copy
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from temporal_data import TemporalDataset
from networks import build_model,load_weights

def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def get_split(seed=123,nval=160,fold=-1,folds=5):
    counts=json.load(open(Path(__file__).parent/'experiments/label_counts.json'));ids=sorted(counts)
    rng=np.random.default_rng(seed)
    if fold>=0:
        meta=json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json'));tr=[];va=[]
        for tile in sorted(set(v['tile'] for v in meta.values())):
            group=list(rng.permutation([i for i in ids if meta[i]['tile']==tile]))
            va.extend(group[fold::folds]);tr.extend([i for j,i in enumerate(group) if j%folds!=fold])
        return sorted(tr),sorted(va)
    # Find a fixed random holdout with usable support for all rare classes.
    for _ in range(100):
        shuffled=list(rng.permutation(ids)); val=shuffled[:nval]
        vc=np.array([counts[i] for i in val]).sum(0)
        if vc[:19].min()>4000:break
    return sorted(shuffled[nval:]),sorted(val)
def confmat(pred,y):
    valid=y!=19
    return torch.bincount(y[valid]*19+pred[valid],minlength=361).reshape(19,19)
def scores(cm):
    c=cm.double();iou=c.diag()/(c.sum(0)+c.sum(1)-c.diag()).clamp_min(1)
    return iou.mean().item(),iou.cpu().tolist()
def loss_fn(logits,y,weights,dice_weight=.25):
    ce=F.cross_entropy(logits.float(),y,weight=weights,ignore_index=19)
    if dice_weight:
        mask=(y!=19);oh=F.one_hot(y.clamp_max(18),19).permute(0,3,1,2).float()*mask[:,None]
        p=logits.float().softmax(1)*mask[:,None]
        inter=(p*oh).sum((0,2,3));union=(p+oh).sum((0,2,3))
        active=oh.sum((0,2,3))>0
        dice=(1-(2*inter+1)/(union+1))[active].mean()
        return ce+dice_weight*dice
    return ce
def lovasz_loss(logits,y):
    valid=y.flatten()!=19;labels=y.flatten()[valid]
    p=logits.float().softmax(1).permute(1,0,2,3).reshape(19,-1)[:,valid]
    fg=(labels[None]==torch.arange(19,device=y.device)[:,None]).float()
    errors,order=(fg-p).abs().sort(dim=1,descending=True)
    fg_sorted=fg.gather(1,order);count=fg.sum(1,keepdim=True)
    intersection=count-fg_sorted.cumsum(1);union=count+(1-fg_sorted).cumsum(1)
    grad=1-intersection/union.clamp_min(1)
    grad=torch.cat([grad[:,:1],grad[:,1:]-grad[:,:-1]],1)
    return (errors*grad).sum(1)[count[:,0]>0].mean()
@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval();cm=torch.zeros(19,19,dtype=torch.int64,device=device)
    for batch in loader:
        x,d,t,y=batch[:4]
        extra={'features':batch[4].to(device,non_blocking=True)} if len(batch)>4 else {}
        x=x.to(device,non_blocking=True);d=d.to(device);t=t.to(device);y=y.to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x,d,t,**extra)
        cm+=confmat(p.argmax(1),y)
    return scores(cm)
def save(path,model,config,step,score,extra=None):
    obj={'model':{k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('encoder.') or '.lora_' in k},'config':config,'step':step,'score':score}
    if extra:obj.update(extra)
    temp=str(path)+'.tmp';torch.save(obj,temp);os.replace(temp,path)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',default='utae',choices=['utae','multi','compact','preutae','preeff','pixel','seasonpixel','seasonrecurrent','pixeltransformer','pixelspatial','pixeldino','pixelmultidino','pixelmultinirdino','pixelmultidino2','season','smallseason','tcn','dino','dinolora','utaedino']);ap.add_argument('--out',required=True)
    ap.add_argument('--steps',type=int,default=8000);ap.add_argument('--batch',type=int,default=12)
    ap.add_argument('--stop-after',type=int,default=0)
    ap.add_argument('--max-wall-seconds',type=int,default=13800)
    ap.add_argument('--compile',action='store_true')
    ap.add_argument('--fold',type=int,default=-1);ap.add_argument('--folds',type=int,default=5);ap.add_argument('--split-seed',type=int,default=123)
    ap.add_argument('--tile',type=int,default=-1)
    ap.add_argument('--dates',type=int,default=24);ap.add_argument('--bins',type=int,default=18)
    ap.add_argument('--width',type=int,default=32);ap.add_argument('--backbone',default='resnet34')
    ap.add_argument('--depth',type=int,default=0);ap.add_argument('--spatial-depth',type=int,default=0)
    ap.add_argument('--indices',action='store_true');ap.add_argument('--copy-paste',type=float,default=0)
    ap.add_argument('--mosaic',type=float,default=0)
    ap.add_argument('--balanced',type=float,default=0)
    ap.add_argument('--composite-version',type=int,default=1)
    ap.add_argument('--heads',type=int,default=8);ap.add_argument('--pixel-width',type=int,default=128);ap.add_argument('--pixel-norm',action='store_true')
    ap.add_argument('--temporal-conv',type=int,default=0)
    ap.add_argument('--adaptive',action='store_true')
    ap.add_argument('--season-norm',action='store_true')
    ap.add_argument('--joint-depth',type=int,default=0)
    ap.add_argument('--reconstruction',type=float,default=0)
    ap.add_argument('--parcel-loss',type=float,default=0)
    ap.add_argument('--crop',type=int,default=128)
    ap.add_argument('--train-prefixes',default='')
    ap.add_argument('--freeze-bn',action='store_true')
    ap.add_argument('--teacher',default='');ap.add_argument('--distill',type=float,default=.5)
    ap.add_argument('--offline-teacher',default='')
    ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--weight-power',type=float,default=.25)
    ap.add_argument('--dice',type=float,default=.25);ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--lovasz',type=float,default=0)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--full',action='store_true')
    ap.add_argument('--eval-every',type=int,default=500);ap.add_argument('--resume',default='')
    ap.add_argument('--ema',type=float,default=.995);ap.add_argument('--cropmix',type=float,default=.0)
    args=ap.parse_args();seed_all(args.seed);torch.set_num_threads(4)
    last_step=min(args.steps,args.stop_after) if args.stop_after else args.steps
    deterministic=os.environ.get('PASTIS_CUDNN_DETERMINISTIC','1')=='1'
    torch.backends.cudnn.benchmark=not deterministic;torch.backends.cudnn.deterministic=deterministic;torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    config={k:getattr(args,k) for k in ['kind','width','bins','backbone','depth','spatial_depth','indices','composite_version','heads','pixel_width','pixel_norm','temporal_conv','adaptive','season_norm','joint_depth','reconstruction']}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    tr,va=get_split(args.split_seed,fold=args.fold,folds=args.folds);
    if args.full:tr=sorted(tr+va)
    if args.tile>=0:
        from temporal_data import TILES
        metadata=json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json'))
        tr=[i for i in tr if metadata[i]['tile']==TILES[args.tile]]
        va=[i for i in va if metadata[i]['tile']==TILES[args.tile]]
    json.dump({'train':tr,'val':va},open(out.with_suffix('.split.json'),'w'))
    if args.offline_teacher and (args.kind!='pixel' or args.crop!=128 or args.parcel_loss):raise ValueError('Offline distillation currently supports full-patch pixel models')
    train=TemporalDataset(os.environ.get('PASTIS_TRAIN','/app/data/train'),tr,args.kind,args.dates,True,last_step*args.batch,args.seed,bins=args.bins,copy_paste=args.copy_paste,mosaic=args.mosaic,composite_version=args.composite_version,balanced=args.balanced,return_parcels=args.parcel_loss>0,teacher_cache=args.offline_teacher)
    val=TemporalDataset(os.environ.get('PASTIS_TRAIN','/app/data/train'),va,args.kind,0 if args.dates==0 else 32,False,bins=args.bins,composite_version=args.composite_version)
    loader=DataLoader(train,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True,prefetch_factor=3,generator=torch.Generator().manual_seed(args.seed))
    vl=DataLoader(val,batch_size=max(2,args.batch//2),num_workers=4,pin_memory=True,persistent_workers=True)
    device=torch.device('cuda');model=build_model(config,True).to(device)
    if args.resume:
        load_weights(model,torch.load(args.resume,map_location='cpu',weights_only=False)['model'])
    if args.train_prefixes:
        prefixes=tuple(args.train_prefixes.split(','))
        for name,param in model.named_parameters():param.requires_grad_(name.startswith(prefixes))
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    teacher=None
    if args.teacher:
        tc=torch.load(args.teacher,map_location='cpu',weights_only=False)
        teacher=build_model(tc['config']);load_weights(teacher,tc['model']);teacher.to(device).eval()
        for p in teacher.parameters():p.requires_grad_(False)
    model_params=[p for p in model.parameters() if p.requires_grad]
    ema_params=[p for p,q in zip(ema.parameters(),model.parameters()) if q.requires_grad]
    opt=torch.optim.AdamW(model_params,lr=args.lr,weight_decay=.01)
    label_counts=json.load(open(Path(__file__).parent/'experiments/label_counts.json'))
    counts=np.array([label_counts[i] for i in tr]).sum(0)[:19]
    counts=np.maximum(counts,1)
    weights=(counts.max()/counts)**args.weight_power;weights=weights/weights.mean()
    weights=torch.tensor(weights,dtype=torch.float32,device=device)
    compute_model=torch.compile(model,mode='default') if args.compile else model
    def training_mode():
        model.train()
        if args.freeze_bn:
            for module in model.modules():
                if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
    best=-1;start=time.monotonic();losses=[];training_mode()
    log=open(out.with_suffix('.jsonl'),'a',buffering=1)
    print(json.dumps(vars(args)),flush=True)
    for step,batch in enumerate(loader,1):
        x,d,t,y=batch[:4]
        extra={'features':batch[4].to(device,non_blocking=True)} if args.kind in ('dino','utaedino','pixeldino','pixelmultidino','pixelmultinirdino','pixelmultidino2') else {}
        x=x.to(device,non_blocking=True);d=d.to(device,non_blocking=True);t=t.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
        if args.crop<128:
            offy,offx=np.random.randint(0,129-args.crop,2)
            x=x[...,offy:offy+args.crop,offx:offx+args.crop];y=y[...,offy:offy+args.crop,offx:offx+args.crop]
        lr=args.lr*min(1,step/150)*(.04+.96*(1+math.cos(math.pi*step/args.steps))/2)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            try:outputs=compute_model(x,d,t,aux=True,**extra)
            except Exception as err:
                if compute_model is model:raise
                print('Compilation failed; using ordinary PyTorch:',repr(err),flush=True)
                compute_model=model;torch._dynamo.reset();torch.cuda.empty_cache()
                outputs=model(x,d,t,aux=True,**extra)
            pred,aux=outputs[:2]
            loss=loss_fn(pred,y,weights,args.dice)+.2*loss_fn(aux,y,weights,0)
            if args.parcel_loss:
                regions=batch[-1].to(device)
                if args.crop<128:regions=regions[...,offy:offy+args.crop,offx:offx+args.crop]
                regions=regions+torch.arange(len(y),device=device)[:,None,None]*2048
                keep=regions%2048!=0;index=regions[keep];npool=len(y)*2048
                sums=torch.zeros(npool,19,device=device);sums.index_add_(0,index,pred.float().permute(0,2,3,1)[keep])
                counts=torch.bincount(index,minlength=npool).float();labels=torch.zeros(npool,dtype=torch.long,device=device)
                labels.scatter_reduce_(0,index,y[keep],reduce='amax',include_self=False)
                present=counts>0
                if present.any():loss=loss+args.parcel_loss*F.cross_entropy(sums[present]/counts[present,None],labels[present],weight=weights)
            if args.reconstruction:
                b,nt,_,hh,ww=x.shape
                rec=outputs[2].reshape(b,18,10,hh,ww).float()
                pos=((d-15)/(403-15)*17).clamp(0,17)
                low=pos.floor().long();high=(low+1).clamp_max(17);alpha=(pos-low)[:,:,None,None,None]
                low=low[:,:,None,None,None].expand(-1,-1,10,hh,ww);high=high[:,:,None,None,None].expand_as(low)
                estimate=rec.gather(1,low)*(1-alpha)+rec.gather(1,high)*alpha
                quality=torch.exp(-(x[:,:,0].float()*1943+1166-900).clamp_min(0)/900)*(d>=-100)[:,:,None,None]
                error=F.smooth_l1_loss(estimate,x.float(),reduction='none').mean(2)
                loss=loss+args.reconstruction*(error*quality).sum()/quality.sum().clamp_min(1)
            if args.lovasz:loss=loss+args.lovasz*lovasz_loss(pred,y)
            if args.offline_teacher:
                target=batch[4].to(device).float().clamp_min(1e-6);target=target/target.sum(1,keepdim=True)
                kd=F.kl_div(pred.float().log_softmax(1),target,reduction='none').sum(1)
                kd_weight=torch.where(y!=19,1.,.2*(target.max(1).values>.8).float())
                loss=loss+args.distill*(kd*kd_weight).mean()
            if teacher is not None:
                with torch.no_grad():teacher_pred=teacher(x,d,t)
                kd=F.kl_div((pred.float()/2).log_softmax(1),(teacher_pred.float()/2).softmax(1),reduction='none').sum(1)*4
                kd_weight=torch.where(y!=19,1.,.2)
                loss=loss+args.distill*(kd*kd_weight).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
        with torch.no_grad():
            decay=min(args.ema,(1+step)/(10+step))
            torch._foreach_lerp_(ema_params,model_params,1-decay)
            for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
        losses.append(loss.detach())
        if step%50==0:
            entry={'step':step,'loss':round(torch.stack(losses).mean().item(),4),'lr':round(lr,7),'seconds':round(time.monotonic()-start,1)}
            print(json.dumps(entry),flush=True);log.write(json.dumps(entry)+'\n');losses=[]
        stopping=step==last_step or time.monotonic()-start>=args.max_wall_seconds
        if step%args.eval_every==0 or stopping:
            if args.full:
                score=None;iou=None
            else:
                score,iou=evaluate(ema,vl,device)
                entry={'step':step,'miou':round(score,5),'iou':[round(i,4) for i in iou],'seconds':round(time.monotonic()-start,1)}
                print(json.dumps(entry),flush=True);log.write(json.dumps(entry)+'\n')
            save(out,ema,config,step,score)
            if score is not None and score>best:
                best=score;save(out.with_name(out.stem+'_best.pt'),ema,config,step,score)
            training_mode()
        if step%2000==0:save(out.with_name(out.stem+f'_s{step}.pt'),ema,config,step,None)
        if stopping:break
    print('FINISHED',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
