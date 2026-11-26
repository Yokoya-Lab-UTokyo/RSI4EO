import argparse,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from features import make_features
from seasonal import SeasonalNet
from networks import build_model,RAW_MODELS

def read_feature(task):
    path,dates=task
    return make_features(np.load(path),dates)

def tta_prediction(model,x,dates,typ,tta,device):
    pred=None
    for aug in range(tta):
        if tta<=4:z=x.flip(-1) if aug==1 else x.flip(-2) if aug==2 else x.transpose(-1,-2) if aug==3 else x
        else:
            z=x.rot90(aug//2,(-2,-1))
            if aug%2:z=z.flip(-1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device!='cpu'):
            v=model(z,dates) if typ in RAW_MODELS else model(z)
        v=v.float().softmax(1)
        if tta<=4:v=v.flip(-1) if aug==1 else v.flip(-2) if aug==2 else v.transpose(-1,-2) if aug==3 else v
        else:
            if aug%2:v=v.flip(-1)
            v=v.rot90(-(aug//2),(-2,-1))
        pred=v if pred is None else pred+v
    return pred/tta

def predict_with_crops(model,x,dates,typ,cfg,device):
    shifts=cfg.get('date_shifts')
    if shifts and typ in RAW_MODELS:
        inner=dict(cfg);inner.pop('date_shifts')
        return sum(predict_with_crops(model,x,dates+shift,typ,inner,device) for shift in shifts)/len(shifts)
    temporal=cfg.get('temporal_samples')
    if temporal and typ in RAW_MODELS:
        inner=dict(cfg);inner.pop('temporal_samples')
        prediction=predict_with_crops(model,x,dates,typ,inner,device)
        for index,count in enumerate(temporal):
            rng=np.random.default_rng(1051+index*1009+int(dates[0].sum().item()))
            keep=np.sort(rng.choice(x.shape[1],min(count,x.shape[1]),replace=False))
            keep=torch.as_tensor(keep,device=x.device)
            prediction=prediction+predict_with_crops(model,x[:,keep],dates[:,keep],typ,inner,device)
        return prediction/(len(temporal)+1)
    opts=cfg.get('crops');tta=cfg.get('tta',1)
    if cfg.get('scales'):
        prediction=0.
        for scale in cfg['scales']:
            if scale==1.:z=x
            else:
                size=int(round(x.shape[-1]*scale/8)*8);shape=x.shape
                z=torch.nn.functional.interpolate(x.reshape(-1,shape[-3],shape[-2],shape[-1]),size=(size,size),mode='bilinear',align_corners=False)
                z=z.reshape(*shape[:-2],size,size)
            p=tta_prediction(model,z,dates,typ,tta,device)
            if p.shape[-2:]!=x.shape[-2:]:p=torch.nn.functional.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
            prediction=prediction+p
        return prediction/len(cfg['scales'])
    if not opts:return tta_prediction(model,x,dates,typ,tta,device)
    window=opts.get('window',80);size=opts.get('size',64);grid=opts.get('grid',3);full_weight=opts.get('full_weight',.25)
    points=np.linspace(0,128-window,grid).round().astype(int)
    positions=[(int(y),int(z)) for y in points for z in points]
    patches=torch.cat([x[...,y:y+window,z:z+window] for y,z in positions],0)
    shape=patches.shape
    patches=torch.nn.functional.interpolate(patches.reshape(-1,shape[-3],window,window),size=(size,size),mode='bilinear',align_corners=False)
    patches=patches.reshape(*shape[:-2],size,size)
    crop_dates=dates.expand(len(positions),-1) if dates is not None else None
    p=tta_prediction(model,patches,crop_dates,typ,opts.get('tta',tta),device)
    p=torch.nn.functional.interpolate(p,size=(window,window),mode='bilinear',align_corners=False)
    weight=torch.hann_window(window,periodic=False,device=x.device).clamp_min(.1)
    weight=weight[:,None]*weight[None,:]
    total=torch.zeros(1,19,128,128,device=x.device);denom=torch.zeros(1,1,128,128,device=x.device)
    for j,(y,z) in enumerate(positions):
        total[:,:,y:y+window,z:z+window]+=p[j:j+1]*weight
        denom[:,:,y:y+window,z:z+window]+=weight
    total=total/denom.clamp_min(1e-6)
    if full_weight:
        total=total*(1-full_weight)+tta_prediction(model,x,dates,typ,tta,device)*full_weight
    return total

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='inference.json');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1)
    args=ap.parse_args();torch.set_num_threads(2);torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    device=f'cuda:{args.rank}' if torch.cuda.is_available() else 'cpu'
    cfg=json.load(open(args.config));models=[];dino_extractors={}
    for entry in cfg['models']:
        entry={'path':entry,'weight':1.} if isinstance(entry,str) else entry
        ck=torch.load(entry['path'],map_location='cpu',weights_only=False)
        typ=ck['config'].get('type','seasonal')
        model=build_model(ck['config'])
        model=model.to(device).eval();loaded=model.load_state_dict(ck['model'],strict=not ck['config'].get('partial',False))
        if ck['config'].get('partial') and any(not k.startswith('encoder.') for k in loaded.missing_keys):raise RuntimeError('Missing trained network weights')
        dino=ck['config'].get('dino',False)
        if dino and dino not in dino_extractors:
            if dino=='v2':
                from dino2_features import Dino2Extractor
                dino_extractors[dino]=Dino2Extractor(device,'weights/dino2_pca.pt')
            else:
                from dino_features import DinoExtractor
                dino_extractors[dino]=DinoExtractor(device,'weights/dino_pca.pt')
        cw=torch.tensor(entry.get('class_weights',[1.]*19),device=device)[None,:,None,None]
        scale=entry.get('class_scale')
        scale=torch.tensor(scale,device=device)[None,:,None,None] if scale is not None else None
        models.append((model,entry.get('weight',1.),dino,typ,cw,scale))
    inputs=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    meta=json.load(open(inputs/'metadata.json'))
    paths=sorted(inputs.glob('S2_*.npy'))[args.rank::args.world]
    tasks=[(p,meta[p.stem[3:]]['dates']) for p in paths]
    started=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(p,feat) in enumerate(zip(paths,pool.map(read_feature,tasks)),1):
            x=torch.from_numpy(feat.astype(np.float32))[None].to(device)
            xd={}
            for key,extractor in dino_extractors.items():
                d=extractor(x)
                d=torch.nn.functional.interpolate(d,size=x.shape[-2:],mode='bilinear',align_corners=False)
                xd[key]=torch.cat([x,d],1)
            total=None;denominator=0.
            raw=None;dates=None
            if any(z[3] in RAW_MODELS for z in models):
                from utae import prepare_raw
                from datetime import datetime
                raw=torch.from_numpy(prepare_raw(np.load(p)).astype(np.float32))[None].to(device)
                dates=torch.tensor([[(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[p.stem[3:]]['dates']]],device=device,dtype=torch.float32)
            for model,mweight,dino,typ,cw,scale in models:
                modelx=xd[dino] if dino else x
                if typ in RAW_MODELS:modelx=raw
                pred=predict_with_crops(model,modelx,dates,typ,cfg,device)
                if scale is not None:
                    pred=pred*scale;pred=pred/pred.sum(1,keepdim=True).clamp_min(1e-8)
                if cfg.get('ensemble_mode')=='geometric':pred=pred.clamp_min(1e-7).log()
                pred=pred*mweight*cw
                total=pred if total is None else total+pred
                denominator=denominator+mweight*cw
            total=total/denominator.clamp_min(1e-8)
            if cfg.get('ensemble_mode')=='geometric':total=total.softmax(1)
            bias=cfg.get('class_scale')
            if bias:total=total*torch.tensor(bias,device=device)[None,:,None,None]
            tile_scale=cfg.get('tile_scale',{}).get(meta[p.stem[3:]]['tile'])
            if tile_scale:total=total*torch.tensor(tile_scale,device=device)[None,:,None,None]
            if cfg.get('refine'):
                from refine import diffuse,superpixel
                opts=dict(cfg['refine']);method=opts.pop('method','diffuse')
                total=superpixel(total,x,**opts) if method=='superpixel' else diffuse(total,x,**opts)
            mask=total.argmax(1)[0].byte().cpu().numpy()
            Image.fromarray(mask).save(out/f'{p.stem[3:]}.png')
            if i%25==0 or i==len(paths):print(f'rank {args.rank}: {i}/{len(paths)} in {time.time()-started:.1f}s',flush=True)

if __name__=='__main__':main()
