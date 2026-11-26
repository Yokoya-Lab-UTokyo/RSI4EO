"""Generate training teachers using frozen features of the provided images.

This utility is never called by run.sh. Test-time inference always computes features
from its own current pair through infer.py.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,tifffile,torch
import torch.multiprocessing as mp
from infer import read,load_model,predict

@torch.inference_mode()
def worker(rank,world,args,config,ids):
    torch.set_num_threads(3);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    models=[load_model(s,device) for s in config['models']]
    kinds=set('dinov2' if m.__class__.__name__=='StereoAlignedDinoV2' else 'dinov3' for m in models if 'Dino' in m.__class__.__name__)
    root=Path('/app/data/train/inputs');out=Path(args.output);start=time.time()
    for spec in config['models']:
        (out/spec['name']).mkdir(parents=True,exist_ok=True)
        (out/(spec['name']+'_std')).mkdir(parents=True,exist_ok=True)
    for k,name in enumerate(ids[rank::world]):
        l=read(root/'left'/f'{name}.tif').to(device);r=read(root/'right'/f'{name}.tif').to(device);cache={}
        for kind in kinds:
            directory=Path('/app/dinov2_cache' if kind=='dinov2' else '/app/dino_cache')
            cache[(kind,1.,False,False)]=tuple(torch.from_numpy(np.load(directory/side/f'{name}.npy'))[None].to(device) for side in ('left','right'))
        for model,spec in zip(models,config['models']):
            flips=[False,True] if spec.get('vflip',False) else [False]
            views=torch.stack([predict(model,l,r,scale=s,flip=f,feature_cache=cache,native_dino_scale=spec.get('native_dino_scale',False)) for s in spec.get('scales',[1.]) for f in flips])
            p=views.mean(0);uncertainty=views.std(0,unbiased=False)
            tifffile.imwrite(out/spec['name']/f'{name}.tif',p[0,0].float().cpu().numpy())
            tifffile.imwrite(out/(spec['name']+'_std')/f'{name}.tif',uncertainty[0,0].float().cpu().numpy())
        if k%25==0:print(rank,k+1,len(ids[rank::world]),round(time.time()-start,1),flush=True)
    print('DONE',rank,round(time.time()-start,1),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);ap.add_argument('--ids');args=ap.parse_args()
    config=json.load(open(args.config));ids=sorted(p.stem for p in Path('/app/data/train/labels').glob('*.tif'))
    if args.ids:ids=json.load(open(args.ids))
    mp.spawn(worker,args=(4,args,config,ids),nprocs=4,join=True)
if __name__=='__main__':main()
