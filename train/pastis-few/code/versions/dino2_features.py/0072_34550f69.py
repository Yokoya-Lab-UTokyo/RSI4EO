"""Higher-resolution satellite features from intermediate and final DINO layers."""
import argparse,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from features import N_TIME,N_BANDS,MEAN,SCALE
from dino_features import SEASONS

class Dino2Extractor:
    def __init__(self,device,pca=None):
        from transformers import AutoModel
        self.device=device
        self.model=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True).to(device).eval()
        self.pca=torch.load(pca,map_location=device,weights_only=False) if pca else None
    @torch.inference_mode()
    def __call__(self,x):
        v=x.reshape(-1,N_TIME,N_BANDS,*x.shape[-2:])[:,SEASONS,:10]
        mean=torch.tensor(MEAN,device=x.device)[None,None,:,None,None];scale=torch.tensor(SCALE,device=x.device)[None,None,:,None,None]
        v=((v*scale+mean)[:,:,[2,1,0]].flatten(0,1)/3000.).clamp(0,1).pow(.65)
        v=F.interpolate(v,size=(512,512),mode='bilinear',align_corners=False)
        v=(v-torch.tensor([.430,.411,.296],device=x.device)[None,:,None,None])/torch.tensor([.213,.156,.143],device=x.device)[None,:,None,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=self.model(pixel_values=v,output_hidden_states=True)
            mid=F.layer_norm(out.hidden_states[12][:,5:].float(),(1024,))
            last=F.layer_norm(out.last_hidden_state[:,5:].float(),(1024,))
            y=torch.cat([mid,last],-1)
        if self.pca:
            y=(y-self.pca['mean'])@self.pca['components'].T/self.pca['scale']
        y=y.reshape(x.shape[0],6,32,32,-1).permute(0,1,4,2,3).flatten(1,2)
        return y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--pca',action='store_true');ap.add_argument('--dim',type=int,default=128)
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    root=Path('/app/cache/dino2_raw');root.mkdir(exist_ok=True);start=time.time()
    if not args.pca:
        paths=sorted(Path('/app/cache/features').glob('*.npy'));ex=Dino2Extractor(args.device)
        with ThreadPoolExecutor(6) as pool:
            for i,(p,x) in enumerate(zip(paths,pool.map(np.load,paths)),1):
                if not (root/p.name).exists():
                    x=torch.from_numpy(x.astype(np.float32))[None].to(args.device)
                    np.save(root/p.name,ex(x)[0].cpu().numpy().astype(np.float16))
                if i%100==0 or i==len(paths):print('dino2',i,len(paths),time.time()-start,flush=True)
    else:
        paths=sorted(root.glob('*.npy'));rng=np.random.default_rng(1);samples=[]
        with ThreadPoolExecutor(8) as pool:
            for x in pool.map(np.load,paths):
                x=x.reshape(6,2048,1024).transpose(0,2,1).reshape(-1,2048)
                samples.append(x[rng.choice(len(x),48,replace=False)].astype(np.float32))
        z=torch.from_numpy(np.concatenate(samples)).to(args.device);mean=z.mean(0);z-=mean
        val,vec=torch.linalg.eigh(z.T@z/len(z));comp=vec[:,-args.dim:].T.flip(0);scale=val[-args.dim:].flip(0).sqrt().clamp_min(.03)
        torch.save(dict(mean=mean.cpu(),components=comp.cpu(),scale=scale.cpu()),'weights/dino2_pca.pt')
        print('PCA variance',float(val[-args.dim:].sum()/val.sum()),flush=True)
        dest=Path('/app/cache/dino2');dest.mkdir(exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            for i,(p,x) in enumerate(zip(paths,pool.map(np.load,paths)),1):
                z=torch.from_numpy(x.reshape(6,2048,1024).transpose(0,2,1).copy()).float().to(args.device)
                z=(z-mean)@comp.T/scale
                np.save(dest/p.name,z.permute(0,2,1).reshape(6*args.dim,32,32).cpu().numpy().astype(np.float16))
                if i%100==0:print('PCA transformed',i,time.time()-start,flush=True)

if __name__=='__main__':main()
