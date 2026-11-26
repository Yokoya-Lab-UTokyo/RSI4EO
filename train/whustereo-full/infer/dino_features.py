"""Frozen, per-image DINOv3 satellite features (training cache and inference)."""
from pathlib import Path
import argparse,os,time,json
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

class DinoFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.net=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
        self.register_buffer('mean',torch.tensor([.430,.411,.296]).view(1,3,1,1),persistent=False)
        self.register_buffer('std',torch.tensor([.213,.156,.143]).view(1,3,1,1),persistent=False)
    @torch.inference_mode()
    def forward(self,x):
        # Input is a per-image z-score, as in the stereo CNN.
        x=(x*.18+.5).clamp(0,1).repeat(1,3,1,1)
        x=(x-self.mean)/self.std
        h,w=x.shape[-2:]
        with torch.autocast('cuda',dtype=torch.bfloat16):out=self.net(pixel_values=x,output_hidden_states=True)
        mid=F.layer_norm(out.hidden_states[12][:,5:].float(),(1024,))
        last=out.last_hidden_state[:,5:].float()
        feat=torch.cat([mid,last],-1).transpose(1,2).reshape(x.shape[0],2048,h//16,w//16)
        return feat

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
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='/app/data/train/inputs');ap.add_argument('--out',default='/app/dino_cache');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--gpus',type=int,default=4)
    args=ap.parse_args();items=[]
    for side in ['left','right']:
        for p in sorted((Path(args.data)/side).glob('*.tif')):items.append((str(p),str(Path(args.out)/side/(p.stem+'.npy'))))
    if args.limit:items=items[:args.limit]
    if args.gpus==1:worker(0,1,args,items)
    else:mp.spawn(worker,args=(args.gpus,args,items),nprocs=args.gpus,join=True)
if __name__=='__main__':main()
