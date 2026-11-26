"""Frozen, per-image DINOv3 satellite features (training cache and inference)."""
from pathlib import Path
import argparse,os,time,json
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

from dinov2_features import DinoV2Features as DinoFeatures

@torch.inference_mode()
def worker(rank,world,args,items):
    torch.set_num_threads(3);torch.cuda.set_device(rank);torch.backends.cuda.matmul.allow_tf32=True
    model=DinoFeatures().cuda();start=time.time();batch=[]
    for count,(f,out) in enumerate(items[rank::world]):
        if Path(out).exists():continue
        x=tifffile.imread(f).astype(np.float32);x=np.clip((x-x.mean())/max(float(x.std()),1e-6),-6,6)
        feat=model(torch.from_numpy(x)[None,None].cuda())[0].cpu().numpy().astype(np.float16)
        Path(out).parent.mkdir(parents=True,exist_ok=True);np.save(out,feat)
        if count%25==0:print(f'DINO GPU {rank}: {count+1}/{len(items[rank::world])}, {time.time()-start:.1f}s',flush=True)
    print(f'DINO GPU {rank} completed {time.time()-start:.1f}s',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='/app/data/train/inputs');ap.add_argument('--out',default='/app/dinov2_cache');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--gpus',type=int,default=4)
    args=ap.parse_args();items=[]
    for side in ['left','right']:
        for p in sorted((Path(args.data)/side).glob('*.tif')):items.append((str(p),str(Path(args.out)/side/(p.stem+'.npy'))))
    if args.limit:items=items[:args.limit]
    if args.gpus==1:worker(0,1,args,items)
    else:mp.spawn(worker,args=(args.gpus,args,items),nprocs=args.gpus,join=True)
if __name__=='__main__':main()
