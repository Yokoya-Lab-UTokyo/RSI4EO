"""Frozen satellite DINOv3 features and an unsupervised PCA bottleneck."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from features import MEAN,SCALE,N_TIME,N_BANDS

SEASONS=[1,10,13,16,19,23]

def rgb_from_features(x):
    v=x.reshape(-1,N_TIME,N_BANDS,*x.shape[-2:])[:,SEASONS,:10]
    mean=torch.tensor(MEAN,device=x.device)[None,None,:,None,None]
    scale=torch.tensor(SCALE,device=x.device)[None,None,:,None,None]
    v=(v*scale+mean)[:,:,[2,1,0]].flatten(0,1)/3000.
    v=F.interpolate(v.clamp(0,1),size=(256,256),mode='bilinear',align_corners=False)
    return (v-torch.tensor([.430,.411,.296],device=x.device)[None,:,None,None])/torch.tensor([.213,.156,.143],device=x.device)[None,:,None,None]

class DinoExtractor:
    def __init__(self,device,pca=None):
        from transformers import AutoModel
        self.device=device
        self.model=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True).to(device).eval()
        self.pca=torch.load(pca,map_location=device,weights_only=False) if pca else None
    @torch.inference_mode()
    def __call__(self,x):
        rgb=rgb_from_features(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.model(pixel_values=rgb).last_hidden_state[:,5:].float()
        if self.pca:
            y=(y-self.pca['mean'])@self.pca['components'].T
            y=y/self.pca['scale']
        y=y.reshape(x.shape[0],6,16,16,-1).permute(0,1,4,2,3).flatten(1,2)
        return y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='/app/cache/features');ap.add_argument('--out',default='/app/cache/dino_raw')
    ap.add_argument('--device',default='cuda:3');ap.add_argument('--pca',action='store_true');ap.add_argument('--dim',type=int,default=64)
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    if not args.pca:
        paths=sorted(Path(args.cache).glob('*.npy'));ex=DinoExtractor(args.device);start=time.time()
        with ThreadPoolExecutor(8) as pool:
            for i,(p,x) in enumerate(zip(paths,pool.map(np.load,paths)),1):
                target=dest/p.name
                if not target.exists():
                    x=torch.from_numpy(x.astype(np.float32))[None].to(args.device)
                    feat=ex(x)[0].cpu().numpy().astype(np.float16)
                    np.save(target,feat)
                if i%100==0 or i==len(paths):print(f'dino {i}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    else:
        paths=sorted(Path(args.out).glob('*.npy'));rng=np.random.default_rng(1)
        samples=[]
        with ThreadPoolExecutor(8) as pool:
            for x in pool.map(np.load,paths):
                x=x.reshape(6,1024,256).transpose(0,2,1).reshape(-1,1024)
                samples.append(x[rng.choice(len(x),48,replace=False)].astype(np.float32))
        z=torch.from_numpy(np.concatenate(samples)).to(args.device);mean=z.mean(0);z-=mean
        cov=z.T@z/len(z);val,vec=torch.linalg.eigh(cov);comp=vec[:,-args.dim:].T.flip(0)
        scale=val[-args.dim:].flip(0).sqrt().clamp_min(.03)
        pca=dict(mean=mean.cpu(),components=comp.cpu(),scale=scale.cpu())
        torch.save(pca,'weights/dino_pca.pt');print('PCA variance',float(val[-args.dim:].sum()/val.sum()),flush=True)
        out=Path('/app/cache/dino');out.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            for i,(p,x) in enumerate(zip(paths,pool.map(np.load,paths)),1):
                z=torch.from_numpy(x.reshape(6,1024,256).transpose(0,2,1).copy()).float().to(args.device)
                z=((z-mean)@comp.T)/scale
                z=z.permute(0,2,1).reshape(6*args.dim,16,16).cpu().numpy().astype(np.float16)
                np.save(out/p.name,z)
                if i%200==0:print('PCA transformed',i,flush=True)

if __name__=='__main__':main()
