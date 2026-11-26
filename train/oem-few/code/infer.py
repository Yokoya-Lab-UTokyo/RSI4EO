"""Overlapping-window neural segmentation, sharded across available GPUs."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from oem_model import load_model
from oem_data import read_rgb
from refine import guided_probabilities


def metres_per_pixel(path):
    import warnings
    import rasterio
    from pyproj import Transformer, Geod, network
    network.set_network_enabled(False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',rasterio.errors.NotGeoreferencedWarning)
            with rasterio.open(path) as dataset:
                if not dataset.crs:return None
                transform=Transformer.from_crs(dataset.crs,4326,always_xy=True)
                column,row=dataset.width/2,dataset.height/2
                points=[transform.transform(*(dataset.transform*(column+dx,row+dy)))
                        for dx,dy in [(0,0),(1,0),(0,1)]]
        geod=Geod(ellps='WGS84')
        resolution=sum(geod.inv(*points[0],*point)[2] for point in points[1:])/2
        return resolution if math.isfinite(resolution) and .05<resolution<5 else None
    except (ValueError,RuntimeError,rasterio.errors.RasterioError):
        return None


def starts(length,window,stride,uniform=False):
    if length<=window: return [0]
    if uniform:
        spacing=min(window,stride*(1.05 if uniform=='relaxed' else 1.))
        return [round(v) for v in np.linspace(0,length-window,math.ceil((length-window)/spacing)+1)]
    return list(range(0,length-window,stride))+[length-window]


def transform_view(x,aug,inverse=False):
    if inverse and aug>=4: x=x.transpose(-1,-2)
    if aug%4 in [1,3]: x=x.flip(-1)
    if aug%4 in [2,3]: x=x.flip(-2)
    if not inverse and aug>=4: x=x.transpose(-1,-2)
    return x


def transform_boxes(boxes,aug):
    y0,x0,y1,x1=boxes.unbind(-1)
    if aug%4 in (1,3):x0,x1=1-x1,1-x0
    if aug%4 in (2,3):y0,y1=1-y1,1-y0
    if aug>=4:y0,x0,y1,x1=x0,y0,x1,y1
    return torch.stack([y0,x0,y1,x1],-1)


@torch.inference_mode()
def predict(model, x, crop=512, stride=384, batch=8, tta=1, uniform=False, tta_batch=False):
    _,h,w=x.shape
    context_features=None
    if getattr(model,'backbone_name',None)=='dinov2_scene':
        context_size=model.config.get('context_size',504)
        context=torch.stack([F.interpolate(transform_view(x,aug)[None],size=(context_size,context_size),mode='bilinear',align_corners=False)[0] for aug in range(tta)])
        with torch.autocast('cuda',dtype=torch.bfloat16):context_features=model.encode(context)
    x=F.pad(x,(0,max(0,crop-w),0,max(0,crop-h)),mode='replicate')
    hp,wp=x.shape[-2:]
    coords=[(y,z) for y in starts(hp,crop,stride,uniform) for z in starts(wp,crop,stride,uniform)]
    accum=torch.zeros((8,hp,wp),device=x.device,dtype=torch.float32)
    denom=torch.zeros((1,hp,wp),device=x.device,dtype=torch.float32)
    t=torch.linspace(-1,1,crop,device=x.device)
    window=(torch.exp(-t**2/(2*.5**2))[:,None]*torch.exp(-t**2/(2*.5**2))[None,:]).clamp_min(.03)
    def forward_views(crops,part,views):
        if context_features is None:return model(crops)
        base=crops.new_tensor([[y/h,z/w,(y+crop)/h,(z+crop)/w] for y,z in part])
        boxes=torch.cat([transform_boxes(base,aug) for aug in views])
        features=[torch.cat([f[aug:aug+1].expand(len(part),-1,-1,-1) for aug in views]) for f in context_features]
        return model(crops,boxes=boxes,context_features=features)
    for off in range(0,len(coords),batch):
        part=coords[off:off+batch]
        crops=torch.stack([x[:,y:y+crop,z:z+crop] for y,z in part])
        prob=None
        if tta_batch:
            xx=torch.cat([transform_view(crops,aug) for aug in range(tta)])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=forward_views(xx,part,list(range(tta))).float().softmax(1)
            for aug,pp in enumerate(output.chunk(tta)):
                pp=transform_view(pp,aug,inverse=True)
                prob=pp if prob is None else prob+pp
        else:
            for aug in range(tta):
                xx=transform_view(crops,aug)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=forward_views(xx,part,[aug])
                logits=transform_view(logits,aug,inverse=True)
                pp=logits.float().softmax(1)
                prob=pp if prob is None else prob+pp
        prob=prob/tta
        for i,(y,z) in enumerate(part):
            accum[:,y:y+crop,z:z+crop]+=prob[i]*window
            denom[:,y:y+crop,z:z+crop]+=window
    return (accum/denom)[:,:h,:w]


@torch.inference_mode()
def predict_global(model,x,tta=4):
    total=None
    # Transposed views of non-square tiles form a separate batch.
    for offset in range(0,tta,4):
        views=list(range(offset,min(offset+4,tta)))
        xx=torch.stack([transform_view(x,aug) for aug in views])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            probs=model(xx).float().softmax(1)
        for aug,prob in zip(views,probs):
            prob=transform_view(prob,aug,inverse=True)
            total=prob if total is None else total+prob
    return total/tta


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='inference.json')
    ap.add_argument('--weights',nargs='+')
    ap.add_argument('--crop',type=int,default=512)
    ap.add_argument('--stride',type=int,default=384)
    ap.add_argument('--tta',type=int,default=1)
    ap.add_argument('--tta-batch',action='store_true')
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--threshold',type=float,default=0.)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--dynamic',action='store_true',help='Claim unlabelled work dynamically across GPU workers.')
    ap.add_argument('--save-probabilities',action='store_true',help='Save compact teacher probabilities for training only.')
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    if args.weights:
        settings=[dict(path=p,crop=args.crop,stride=args.stride,tta=args.tta,tta_batch=args.tta_batch) for p in args.weights]
    else:
        with open(args.config) as f: settings=json.load(f)['models']
    model_cache={}
    models=[]
    for s in settings:
        if s['path'] not in model_cache: model_cache[s['path']]=load_model(s['path'])
        models.append(model_cache[s['path']])
    files=sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in ['.tif','.tiff'])
    if args.limit: files=files[:args.limit]
    if not args.dynamic:files=files[args.shard::args.shards]
    output=Path(args.output);output.mkdir(exist_ok=True,parents=True)
    if args.save_probabilities:(output/'probabilities').mkdir(exist_ok=True)
    if args.dynamic:(output/'.claims').mkdir(exist_ok=True)
    started=time.time()
    processed=0
    for index,p in enumerate(files):
        if (output/(p.stem+'.png')).exists(): continue
        claim=None
        if args.dynamic:
            claim=output/'.claims'/(p.stem+'.claim')
            try:fd=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
            except FileExistsError:continue
            os.close(fd)
            if (output/(p.stem+'.png')).exists():
                claim.unlink(missing_ok=True)
                continue
        rgb=read_rgb(p)
        resolution=metres_per_pixel(p) if any('gsd_target' in s for s in settings) else None
        h,w=rgb.shape[:2]
        x=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).cuda().float()/255.
        total=None;norm=0.
        classwise=any('class_weights' in s for s in settings)
        for model,s in zip(models,settings):
            scale=s.get('scale',1.)
            if resolution is not None and 'gsd_target' in s and not s.get('global',False):
                scale*=min(1.4,max(.75,(resolution/s['gsd_target'])**s.get('gsd_power',.5)))
            xx=x if scale==1. else F.interpolate(x[None],scale_factor=scale,mode='bilinear',align_corners=False)[0]
            if s.get('global',False):pp=predict_global(model,xx,s.get('tta',1))
            else:pp=predict(model,xx,s.get('crop',512),s.get('stride',384),s.get('batch',args.batch),s.get('tta',1),s.get('uniform',False),s.get('tta_batch',False))
            if scale!=1.: pp=F.interpolate(pp[None],size=(h,w),mode='bilinear',align_corners=False)[0]
            temperature=float(s.get('temperature',1.))
            if temperature!=1.:
                assert temperature>0
                pp=pp.clamp_min(1e-8).pow(1/temperature)
                pp/=pp.sum(0,keepdim=True).clamp_min(1e-8)
            weight=s.get('weight',1.)
            if 'class_weights' in s:
                weight=weight*pp.new_tensor(s['class_weights']).view(8,1,1)
            total=pp*weight if total is None else total+pp*weight
            norm=norm+weight
        total/=norm
        if classwise:
            total/=total.sum(0,keepdim=True).clamp_min(1e-8)
        if settings[0].get('guided_radius',0):
            total=guided_probabilities(x,total,settings[0]['guided_radius'],settings[0].get('guided_eps',.005))
        if 'output_priors' in settings[0]:
            priors=total.new_tensor(settings[0]['output_priors']).view(8,1,1)
            assert (priors>0).all(), 'Class probability multipliers must be positive.'
            total*=priors
            total/=total.sum(0,keepdim=True).clamp_min(1e-8)
        confidence,pred=total.max(0)
        if args.save_probabilities:
            compact=F.adaptive_avg_pool2d(total[None],((h+3)//4,(w+3)//4))[0]
            compact=(compact.clamp(0,1)*255).round().to(torch.uint8).cpu().numpy()
            probability_path=output/'probabilities'/(p.stem+'.npz')
            temporary=probability_path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,probabilities=compact)
            os.replace(temporary,probability_path)
        mask=(pred+1).to(torch.uint8)
        if args.threshold: mask[confidence<args.threshold]=0
        temp=output/(p.stem+'.tmp.png')
        Image.fromarray(mask.cpu().numpy()).save(temp)
        os.replace(temp,output/(p.stem+'.png'))
        if claim is not None:claim.unlink(missing_ok=True)
        processed+=1
        if processed%10==0 or processed==1:
            print(f'shard {args.shard}: {processed} completed, {time.time()-started:.1f}s',flush=True)
    print(f'shard {args.shard}: complete, {processed} tiles written, {time.time()-started:.1f}s',flush=True)


if __name__=='__main__': main()
