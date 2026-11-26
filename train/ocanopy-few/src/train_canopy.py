"""Train a masked height regressor; invoke via a four-hour timeout."""
import argparse,copy,json,math,os,random,time,uuid
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from canopy_model import CanopyDINO
from canopy_data import CanopyCrops,CanopyValidation

def atomic_save(obj,path):
    path=Path(path);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def height_classification_errors(logits,target,mask):
    """Soft metre-bin targets, with invalid heights safely excluded by the mask."""
    if logits.shape[-2:]!=target.shape[-2:]:
        target=F.interpolate(target[:,None],size=logits.shape[-2:],mode='nearest')[:,0]
        mask=F.interpolate(mask[:,None].float(),size=logits.shape[-2:],mode='nearest')[:,0]
    target=target.clamp(0,60);lo=target.long();hi=(lo+1).clamp_max(60);fraction=target-lo
    log_prob=F.log_softmax(logits.float(),dim=1)
    error=-(1-fraction)*log_prob.gather(1,lo[:,None])[:,0]-fraction*log_prob.gather(1,hi[:,None])[:,0]
    return error*mask,mask

@torch.inference_mode()
def validate(model,loader,device,window=0):
    model.eval();tot=torch.zeros(4,device=device,dtype=torch.float64)
    bins=torch.zeros(7,2,device=device,dtype=torch.float64)
    edges=[0,2,5,10,15,20,30,60]
    for x,y,m,_ in loader:
        x=x.to(device,non_blocking=True).float()/255.; y=y.to(device);m=m.to(device).bool()
        x=F.pad(x,(0,5,0,5),mode='reflect')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if window:
                from infer_canopy import spatial_predict
                p=spatial_predict(model,x,window)
            else:p=model(x)
            p=p[:,:667,:667].float().clamp(0,60)
        e=p-y; tot+=torch.stack([(e.abs()*m).sum(),(e.square()*m).sum(),(e*m).sum(),m.sum()])
        for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            mm=m&(y>=a)&(y<b); bins[i,0]+=(e.abs()*mm).sum();bins[i,1]+=mm.sum()
    t=tot.cpu().tolist();b=bins.cpu().numpy()
    return {'mae':t[0]/t[3],'rmse':(t[1]/t[3])**.5,'bias':t[2]/t[3],'ranges':(b[:,0]/np.maximum(b[:,1],1)).tolist()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--detail',default='conv')
    ap.add_argument('--lora',type=int,default=0)
    ap.add_argument('--fullres',action='store_true')
    ap.add_argument('--nir',action='store_true')
    ap.add_argument('--backbone',default='v3')
    ap.add_argument('--input-scale',type=float,default=1.)
    ap.add_argument('--normalization',default='sat')
    ap.add_argument('--cls-context',action='store_true')
    ap.add_argument('--scene-context',action='store_true')
    ap.add_argument('--scene-init')
    ap.add_argument('--ordinal-weight',type=float,default=0.)
    ap.add_argument('--unscored-weight',type=float,default=0.)
    ap.add_argument('--val-window',type=int,default=0)
    ap.add_argument('--geometry',choices=['d4','flip','none'],default='d4')
    ap.add_argument('--pseudo-root')
    ap.add_argument('--pseudo-batch',type=int,default=8)
    ap.add_argument('--pseudo-weight',type=float,default=.5)
    ap.add_argument('--pseudo-conf-temp',type=float,default=2.)
    ap.add_argument('--pseudo-strong',action='store_true')
    ap.add_argument('--pseudo-cycle',action='store_true')
    ap.add_argument('--pseudo-ground-weight',type=float,default=.3)
    ap.add_argument('--out',default='weights/dino12');ap.add_argument('--iters',type=int,default=6000)
    ap.add_argument('--batch',type=int,default=12);ap.add_argument('--crop',type=int,default=448)
    ap.add_argument('--blocks',type=int,default=12);ap.add_argument('--width',type=int,default=128)
    ap.add_argument('--lr',type=float,default=3e-4);ap.add_argument('--encoder-lr',type=float,default=1e-5)
    ap.add_argument('--split',default='train');ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--rgb-scale',type=float,default=2.0);ap.add_argument('--scale-aug',type=float,default=.1)
    ap.add_argument('--workers',type=int,default=6);ap.add_argument('--val-every',type=int,default=500)
    ap.add_argument('--resume');ap.add_argument('--warmup',type=int,default=100)
    ap.add_argument('--ema',type=float,default=.995);ap.add_argument('--minutes',type=float,default=220)
    # Keep the checkpoint written at STEP as PATH (STEP:PATH, repeatable); optionally stop after a step.
    ap.add_argument('--save-at',action='append',default=[]);ap.add_argument('--stop-after',type=int,default=0)
    args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    random.seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    if os.environ.get('CANOPY_CUDNN_DETERMINISTIC','1')=='1':torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    save_at=[(int(a.split(':',1)[0]),a.split(':',1)[1]) for a in args.save_at]
    for s,_ in save_at+[(args.stop_after,'')]:
        assert s==0 or s%args.val_every==0 or s==args.iters,('fixed steps must be checkpoint steps',s)
    device='cuda';out=Path(args.out);out.parent.mkdir(exist_ok=True,parents=True)
    model=CanopyDINO(pretrained=True,width=args.width,train_blocks=args.blocks,rgb_scale=args.rgb_scale,detail=args.detail,lora=args.lora,fullres=args.fullres,nir=args.nir,backbone=args.backbone,input_scale=args.input_scale,normalization=args.normalization,cls_context=args.cls_context,scene_context=args.scene_context,ordinal_aux=args.ordinal_weight>0)
    if args.resume:
        ckpt=torch.load(args.resume,map_location='cpu',weights_only=False)
        status=model.load_state_dict(ckpt['model'],strict=False)
        if len(status.missing_keys)>12:
            from collections import Counter
            print('Resume missing modules:',dict(Counter(k.split('.')[0] for k in status.missing_keys)),'unexpected:',status.unexpected_keys,flush=True)
        else:print('Resume:',status,flush=True)
    if args.scene_init:
        if not args.scene_context:raise ValueError('--scene-init requires --scene-context')
        scene_checkpoint=torch.load(args.scene_init,map_location='cpu',weights_only=False)
        scene_weights={k[len('encoder.'):]:v for k,v in scene_checkpoint['model'].items() if k.startswith('encoder.')}
        print('Scene encoder:',model.scene_encoder.load_state_dict(scene_weights),flush=True)
    model.to(device)
    ema=copy.deepcopy(model).eval().requires_grad_(False) if args.ema else None
    opt=torch.optim.AdamW(model.optim_groups(args.lr,args.encoder_lr),weight_decay=.02)
    init_lrs=[g['lr'] for g in opt.param_groups]
    ds=CanopyCrops(args.split,args.crop,args.iters*args.batch,args.seed,scale_aug=args.scale_aug,geometry=args.geometry,return_scene=args.scene_context)
    dl=DataLoader(ds,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0,prefetch_factor=3,generator=torch.Generator().manual_seed(args.seed))
    vl=DataLoader(CanopyValidation(),batch_size=4,num_workers=4,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(args.seed))
    pl=None
    if args.pseudo_root:
        from canopy_pseudo_data import PseudoCrops
        pds=PseudoCrops(args.pseudo_root,args.crop,args.iters*args.pseudo_batch,args.seed+5000,args.scale_aug,args.pseudo_conf_temp,args.geometry,args.pseudo_cycle,args.pseudo_ground_weight,return_scene=args.scene_context)
        pl=iter(DataLoader(pds,batch_size=args.pseudo_batch,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0,prefetch_factor=3,generator=torch.Generator().manual_seed(args.seed+5000)))
        print('Pseudo-label tiles:',len(pds.ids),flush=True)
    started=time.time();best=1e9;train_loss=[]
    log=out.with_suffix('.jsonl').open('a',buffering=1)
    ema_pairs=list(zip(ema.parameters(),model.parameters())) if ema is not None else []
    for step,batch_data in enumerate(dl,1):
        x,y,mask=batch_data[:3]
        scene=batch_data[3] if args.scene_context else None
        model.train()
        if pl is not None:
            pseudo_data=next(pl);px,py,pm=pseudo_data[:3];x=torch.cat([x,px]);y=torch.cat([y,py]);mask=torch.cat([mask,pm])
            if args.scene_context:scene=torch.cat([scene,pseudo_data[3]])
        x=x.to(device,non_blocking=True).float()/255;y=y.to(device,non_blocking=True);mask=mask.to(device,non_blocking=True)
        # Mild brightness and band gain augmentation preserve crown structure.
        gain=torch.empty(x.shape[0],1,1,1,device=device).uniform_(.85,1.15)
        band=torch.empty(x.shape[0],4,1,1,device=device).uniform_(.95,1.05)
        if pl is not None and args.pseudo_strong:
            gain[args.batch:].uniform_(.7,1.3);band[args.batch:].uniform_(.9,1.1)
        x=(x*gain*band).clamp(0,1)
        if scene is not None:scene=(scene.to(device,non_blocking=True).float()/255.*gain*band).clamp(0,1)
        f=min(1,step/max(1,args.warmup))*(.1+.9*.5*(1+math.cos(math.pi*min(step,args.iters)/args.iters)))
        for g,lr in zip(opt.param_groups,init_lrs):g['lr']=lr*f
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            kwargs={'scene_embedding':model.encode_scene(scene)} if scene is not None else {}
            result=model(x,return_aux=args.ordinal_weight>0,**kwargs)
            p,auxiliary=result if args.ordinal_weight>0 else (result,None)
        errors=(p.float()-y).abs()*mask
        loss=errors[:args.batch].sum()/mask[:args.batch].sum().clamp_min(1)
        if args.unscored_weight>0:
            # Optional weak supervision from valid supplied heights outside the scoring mask.
            extra=(mask[:args.batch]==0)&(y[:args.batch]<60)
            loss=loss+args.unscored_weight*((p[:args.batch].float()-y[:args.batch]).abs()*extra).sum()/extra.sum().clamp_min(1)
        if pl is not None:
            loss=loss+args.pseudo_weight*min(1.,step/500)*errors[args.batch:].sum()/mask[args.batch:].sum().clamp_min(1)
        if auxiliary is not None:
            aux_error,aux_mask=height_classification_errors(auxiliary,y,mask)
            aux_loss=aux_error[:args.batch].sum()/aux_mask[:args.batch].sum().clamp_min(1)
            if pl is not None:
                aux_loss=aux_loss+args.pseudo_weight*min(1.,step/500)*aux_error[args.batch:].sum()/aux_mask[args.batch:].sum().clamp_min(1)
            loss=loss+args.ordinal_weight*aux_loss
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if ema is not None:
            decay=min(args.ema,1-1/(step+1))
            with torch.no_grad():
                torch._foreach_lerp_([a for a,b in ema_pairs],[b for a,b in ema_pairs],1-decay)
                for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
        train_loss.append(loss.detach())
        if step%100==0:
            entry={'step':step,'loss':torch.stack(train_loss).mean().item(),'lr':opt.param_groups[0]['lr'],'seconds':round(time.time()-started,1)}
            train_loss=[];print(json.dumps(entry),flush=True);log.write(json.dumps(entry)+'\n')
        if step%args.val_every==0 or step==args.iters or time.time()-started>args.minutes*60:
            target=ema if ema is not None else model
            met=validate(target,vl,device,args.val_window)
            entry={'step':step,('validation' if args.split!='all' else 'training_subset'):met,'seconds':round(time.time()-started,1)}
            print(json.dumps(entry),flush=True);log.write(json.dumps(entry)+'\n')
            ckpt={'model':target.state_dict(),'config':model.config_dict,'step':step,'metrics':met,'args':vars(args)}
            atomic_save(ckpt,out.with_suffix('.last.pt'))
            if args.split=='all' or met['mae']<best:
                best=met['mae'];atomic_save(ckpt,out.with_suffix('.pt'))
            for s,p in save_at:
                if step==s:atomic_save(ckpt,p)
            if args.stop_after and step>=args.stop_after:break
            if time.time()-started>args.minutes*60:break
    print('Finished',out,('last training-subset MAE' if args.split=='all' else 'best local validation MAE'),best,'seconds',round(time.time()-started,1),flush=True)

if __name__=='__main__':main()
