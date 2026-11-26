import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from seasonal import SeasonalNet
from pixelnet import PixelNet
from networks import build_model,RAW_MODELS

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='inference.json');ap.add_argument('--out',default='/app/pseudo/v1')
    ap.add_argument('--cache',default='/app/cache/features');ap.add_argument('--device',default='cuda:3');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1)
    ap.add_argument('--tta',type=int,default=2)
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    cfg=json.load(open(args.config));models=[]
    for entry in cfg['models']:
        entry={'path':entry,'weight':1.} if isinstance(entry,str) else entry
        ck=torch.load(entry['path'],map_location='cpu',weights_only=False);mc=ck['config']
        model=build_model(mc)
        model.load_state_dict(ck['model'],strict=not mc.get('partial',False));model=model.to(args.device).eval()
        cw=torch.tensor(entry.get('class_weights',[1.]*19),device=args.device)[None,:,None,None]
        scale=entry.get('class_scale')
        scale=torch.tensor(scale,device=args.device)[None,:,None,None] if scale is not None else None
        models.append((model,entry.get('weight',1.),mc.get('dino',False),mc.get('type','seasonal'),cw,scale))
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True);paths=sorted(Path(args.cache).glob('*.npy'))[args.rank::args.world];start=time.time()
    meta=json.load(open('/app/data/train/inputs/metadata.json'))
    for i,p in enumerate(paths,1):
        x=torch.from_numpy(np.load(p).astype(np.float32))[None].to(args.device);xd={}
        for key in {m[2] for m in models if m[2]}:
            folder='/app/cache/dino2' if key=='v2' else '/app/cache/dino'
            d=torch.from_numpy(np.load(Path(folder)/p.name).astype(np.float32))[None].to(args.device)
            xd[key]=torch.cat([x,F.interpolate(d,size=x.shape[-2:],mode='bilinear',align_corners=False)],1)
        prob=0.;denom=0.
        raw=None;dates=None
        if any(m[3] in RAW_MODELS for m in models):
            from utae import prepare_raw
            from datetime import datetime
            raw=torch.from_numpy(prepare_raw(np.load(f'/app/data/train/inputs/S2_{p.stem}.npy')).astype(np.float32))[None].to(args.device)
            dates=torch.tensor([[(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[p.stem]['dates']]],device=args.device,dtype=torch.float32)
        for model,w,dino,typ,cw,scale in models:
            z=xd[dino] if dino else x
            if typ in RAW_MODELS:z=raw
            from infer import predict_with_crops
            pred=predict_with_crops(model,z,dates,typ,dict(cfg,tta=args.tta),args.device)
            if scale is not None:
                pred=pred*scale;pred=pred/pred.sum(1,keepdim=True).clamp_min(1e-8)
            if cfg.get('ensemble_mode')=='geometric':pred=pred.clamp_min(1e-7).log()
            prob=prob+pred*w*cw;denom=denom+w*cw
        prob=prob/denom.clamp_min(1e-8)
        if cfg.get('ensemble_mode')=='geometric':prob=prob.softmax(1)
        if cfg.get('class_scale'):
            prob=prob*torch.tensor(cfg['class_scale'],device=args.device)[None,:,None,None]
        prob=prob/prob.sum(1,keepdim=True).clamp_min(1e-8)
        np.save(out/p.name,prob[0].cpu().numpy().astype(np.float16))
        if i%100==0 or i==len(paths):print(f'pseudo {i}/{len(paths)} {time.time()-start:.1f}s',flush=True)

if __name__=='__main__':main()
