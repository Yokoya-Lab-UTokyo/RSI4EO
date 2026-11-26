"""Fixed-weight, independent stereo-pair inference for evaluation."""
import os,sys,json,time,argparse
from pathlib import Path
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from stereo import Stereo

def read(path):
    x=tifffile.imread(path).astype(np.float32)
    x=np.clip((x-x.mean())/max(float(x.std()),1e-6),-6,6)
    return torch.from_numpy(x)[None,None]

def load_model(spec,device):
    ck=torch.load(spec['weights'],map_location='cpu',weights_only=False)
    if ck.get('kind')=='resnet50':
        from stereo_resnet50 import StereoRes50
        net=StereoRes50(**ck['config'],pretrained=False)
    elif ck.get('kind')=='aligned_dinov2':
        from stereo_aligned_dinov2 import StereoAlignedDinoV2
        net=StereoAlignedDinoV2(**ck['config'],pretrained=False)
    elif ck.get('kind')=='aligned_dino':
        from stereo_aligned_dino import StereoAlignedDino
        net=StereoAlignedDino(**ck['config'],pretrained=False)
    elif ck.get('kind')=='recurrent':
        from stereo_recurrent import StereoRecurrent
        net=StereoRecurrent(**ck['config'],pretrained=False)
    elif ck.get('kind')=='finetune':
        from stereo_finetune import StereoFine
        net=StereoFine(**ck['config'],pretrained=False)
    elif ck.get('kind')=='aligned':
        from stereo_aligned import StereoAligned
        net=StereoAligned(**ck['config'],pretrained=False)
    elif ck.get('kind')=='dino':
        from stereo_dino import StereoDino
        net=StereoDino(**ck['config'],pretrained=False)
    else:net=Stereo(**ck['config'],pretrained=False)
    net.load_state_dict(ck['ema'] if spec.get('ema',False) and 'ema' in ck else ck['model'])
    net.temperature=spec.get('temperature',1.);net.regression_radius=spec.get('regression_radius',0)
    return net.to(device).eval()

@torch.inference_mode()
def predict(net,l,r,scale=1.,flip=False,hflip=False,feature_cache=None,native_dino_scale=False):
    h,w=l.shape[-2:]
    original_l,original_r=l,r
    if hasattr(net,'set_disparity_scale'):
        net.set_disparity_scale(scale)
        if hflip:
            net.dmin,net.dmax=1-net.dmax,1-net.dmin
            net.candidates=torch.arange(net.dmin,net.dmax,device=net.candidates.device,dtype=torch.float32).reshape(1,-1,1,1)
    if scale!=1:
        nh,nw=round(h*scale),round(w*scale)
        l=F.interpolate(l,size=(nh,nw),mode='bilinear',align_corners=False)
        r=F.interpolate(r,size=(nh,nw),mode='bilinear',align_corners=False)
    else:nh,nw=h,w
    if flip:l=l.flip(-2);r=r.flip(-2)
    if hflip:l=l.flip(-1);r=r.flip(-1)
    ph=(-nh)%32;pw=(-nw)%32
    l=F.pad(l,(0,pw,0,ph),mode='replicate');r=F.pad(r,(0,pw,0,ph),mode='replicate')
    # Cached DINO training augments the feature grid along with the image. Match
    # that operation at inference; recomputing DINO on a flipped image changes
    # its global scene descriptor and is a different distribution.
    if net.__class__.__name__ in ('StereoDino','StereoAlignedDino','StereoAlignedDinoV2'):
        native=native_dino_scale and scale!=1.
        if native and (ph or pw or hflip):raise ValueError('Native DINO scaling requires whole 32-pixel dimensions and no horizontal flip')
        key=('dinov2' if net.__class__.__name__=='StereoAlignedDinoV2' else 'dinov3',1. if native else float(scale),bool(flip and ph and not native),bool(hflip))
        cached=feature_cache.get(key) if feature_cache is not None else None
        if net.dino_encoder is None and (cached is None or any(x is None for x in cached)):
            if net.__class__.__name__=='StereoAlignedDinoV2':
                from dinov2_features import DinoV2Features as DinoFeatures
            else:from dino_features import DinoFeatures
            net.dino_encoder=DinoFeatures().to(l.device).eval()
        base_l=original_l if native else (l.flip(-2) if flip else l);base_r=original_r if native else (r.flip(-2) if flip else r)
        dl=cached[0] if cached is not None and cached[0] is not None else net.dino_encoder(base_l).to(torch.float16)
        dr=cached[1] if cached is not None and cached[1] is not None else net.dino_encoder(base_r).to(torch.float16)
        if feature_cache is not None:feature_cache[key]=(dl,dr)
        if native:
            size=(l.shape[-2]//16,l.shape[-1]//16)
            dl=F.interpolate(dl.float(),size=size,mode='bilinear',align_corners=False).to(torch.float16)
            dr=F.interpolate(dr.float(),size=size,mode='bilinear',align_corners=False).to(torch.float16)
        if flip:dl=dl.flip(-2);dr=dr.flip(-2)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(l,r,dl,dr)
    else:
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(l,r)
    p=p.float()[...,:nh,:nw]
    if flip:p=p.flip(-2)
    if hflip:p=-p.flip(-1)
    if scale!=1:p=F.interpolate(p,size=(h,w),mode='bilinear',align_corners=False)*(w/nw)
    return p

@torch.inference_mode()
def worker(rank,world,args,config,ids):
    torch.set_num_threads(4);torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda',rank)
    models=[load_model(spec,device) for spec in config['models']]
    per_calibrators=[];shared_encoder=None
    if any(s.get('calibration') for s in config['models']):
        from calibration import load_calibration,dino_stats,pair_stats
        from dino_features import DinoFeatures
        shared_encoder=DinoFeatures().to(device).eval()
        for spec in config['models']:
            if spec.get('calibration'):
                per_calibrators.append(load_calibration(spec['calibration'],device))
            else:per_calibrators.append(None)
    calibrator=None
    if config.get('calibration'):
        from calibration import Calibrator
        calibrator=Calibrator(config['calibration'],device)
    root=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    for k,name in enumerate(ids[rank::world]):
        l=read(root/'left'/f'{name}.tif').to(device);r=read(root/'right'/f'{name}.tif').to(device)
        feature_cache={} if config.get('cache_features',False) else None
        result=None;total=0.
        if shared_encoder is not None:
            df=shared_encoder(l).to(torch.float16);ds=dino_stats(df[0].float().cpu().numpy())
            lr=tifffile.imread(root/'left'/f'{name}.tif').astype(np.float32);rr=tifffile.imread(root/'right'/f'{name}.tif').astype(np.float32)
        for model_index,(net,spec) in enumerate(zip(models,config['models'])):
            scales=spec.get('scales',[1.]);flips=[False,True] if spec.get('vflip',False) else [False]
            model_pred=None
            for scale in scales:
                for flip in flips:
                    p=predict(net,l,r,scale,flip,spec.get('hflip',False),feature_cache,spec.get('native_dino_scale',False))
                    model_pred=p if model_pred is None else model_pred+p
            model_pred=model_pred/(len(scales)*len(flips))
            if shared_encoder is not None and per_calibrators[model_index] is not None:
                vec=np.concatenate([ds,pair_stats(model_pred[0,0].cpu().numpy(),lr,rr)])
                bias=per_calibrators[model_index](torch.from_numpy(vec)[None].to(device)).reshape(1,1,1,1)
                model_pred=model_pred+bias
            mw=spec.get('weight',1.);result=model_pred*mw if result is None else result+model_pred*mw;total+=mw
        pred=(result/total)[0,0].cpu().numpy().astype(np.float32)
        if calibrator is not None:
            left_raw=tifffile.imread(root/'left'/f'{name}.tif').astype(np.float32)
            right_raw=tifffile.imread(root/'right'/f'{name}.tif').astype(np.float32)
            pred,correction=calibrator(pred,l,left_raw,right_raw)
        if config.get('bilateral'):
            import cv2
            cv2.setNumThreads(1);pred=cv2.bilateralFilter(pred,*config['bilateral'])
        if config.get('output_clip'):pred=np.clip(pred,*config['output_clip'])
        if not np.isfinite(pred).all():raise RuntimeError('Non-finite network output')
        tifffile.imwrite(out/f'{name}.tif',pred)
        if k%10==0:print(f'GPU {rank}: {k+1}/{len(ids[rank::world])} pairs, {time.time()-started:.1f}s',flush=True)
    print(f'GPU {rank}: finished {len(ids[rank::world])} pairs in {time.time()-started:.1f}s',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='inference.json');ap.add_argument('--ids');ap.add_argument('--gpus',type=int,default=4)
    args=ap.parse_args()
    config=json.load(open(args.config));ids=sorted(p.stem for p in (Path(args.input)/'left').glob('*.tif'))
    if args.ids:
        use=set(json.load(open(args.ids)));ids=[i for i in ids if i in use]
    n=min(args.gpus,torch.cuda.device_count(),max(1,len(ids)))
    if n<1:raise RuntimeError('CUDA GPU required')
    worker_fn=worker
    if config.get('refiner') or config.get('refiners'):
        from infer_refined import worker as refined_worker
        worker_fn=refined_worker
    if n==1:worker_fn(0,1,args,config,ids)
    else:mp.spawn(worker_fn,args=(n,args,config,ids),nprocs=n,join=True)

if __name__=='__main__':main()
