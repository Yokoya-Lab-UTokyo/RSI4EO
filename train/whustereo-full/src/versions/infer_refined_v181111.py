"""Inference for the learned stereo fusion/refinement pipeline."""
import time
from pathlib import Path
import numpy as np,tifffile,torch
from infer import read,load_model,predict
from calibration import load_calibration,dino_stats,pair_stats
from dino_features import DinoFeatures
from refinement_model import FusionRefiner
from stereo import warp

@torch.inference_mode()
def worker(rank,world,args,config,ids):
    torch.set_num_threads(4);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    models=[load_model(s,device) for s in config['models']];calibrators=[]
    for spec in config['models']:
        calibrators.append(load_calibration(spec['calibration'],device) if spec.get('calibration') else None)
    encoder=DinoFeatures().to(device).eval()
    ck=torch.load(config['refiner'],map_location='cpu',weights_only=False)
    if ck.get('kind')=='distribution':
        from refinement_distribution import DistributionRefiner
        refine=DistributionRefiner(**ck['config']).to(device).eval();refine.decision=config.get('decision','d1')
    else:refine=FusionRefiner(**ck['config']).to(device).eval()
    refine.load_state_dict(ck['model'])
    root=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);started=time.time()
    for k,name in enumerate(ids[rank::world]):
        l=read(root/'left'/f'{name}.tif').to(device);r=read(root/'right'/f'{name}.tif').to(device)
        lr=tifffile.imread(root/'left'/f'{name}.tif').astype(np.float32);rr=tifffile.imread(root/'right'/f'{name}.tif').astype(np.float32)
        df=encoder(l).to(torch.float16);ds=dino_stats(df[0].float().cpu().numpy());raw=[];corrected=[]
        for model,cal,spec in zip(models,calibrators,config['models']):
            views=[predict(model,l,r,s,f) for s in spec.get('scales',[1.]) for f in ([False,True] if spec.get('vflip',False) else [False])]
            p=torch.stack(views).mean(0);raw.append(p)
            if cal is not None:
                vec=np.concatenate([ds,pair_stats(p[0,0].cpu().numpy(),lr,rr)])
                bias=cal(torch.from_numpy(vec)[None].to(device)).reshape(1,1,1,1)
                p=p+bias
            corrected.append(p)
        for index,spec in enumerate(config['models']):
            if 'align_to' in spec:
                delta=(corrected[spec['align_to']]-corrected[index]).flatten(1).median(1).values.reshape(-1,1,1,1)
                corrected[index]=corrected[index]+delta
        preds=torch.cat(corrected,1);physical=raw[config.get('physical_index',1)];wr=warp(r,physical)
        values=[];flips=[(),(-2,),(-1,),(-2,-1)] if config.get('refine_flips',False) else [()]
        for dims in flips:
            tensors=[t.flip(dims) if dims else t for t in (l,wr,physical,preds,df)]
            with torch.autocast('cuda',dtype=torch.bfloat16):p=refine(*tensors)
            values.append(p.flip(dims) if dims else p)
        pred=torch.stack(values).mean(0)
        blend=config.get('refine_blend',1.);pred=blend*pred+(1-blend)*preds.mean(1,keepdim=True)
        p=pred[0,0].float().cpu().numpy().astype(np.float32)
        if not np.isfinite(p).all():raise RuntimeError('Non-finite prediction')
        tifffile.imwrite(out/f'{name}.tif',p)
        if k%10==0:print(f'GPU {rank}: {k+1}/{len(ids[rank::world])} pairs, {time.time()-started:.1f}s',flush=True)
    print(f'GPU {rank}: finished {len(ids[rank::world])} pairs in {time.time()-started:.1f}s',flush=True)
