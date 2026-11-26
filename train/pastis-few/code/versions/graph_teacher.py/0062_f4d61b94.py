"""Smooth training-only pseudo labels on a graph of spectral parcel fragments."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from skimage.segmentation import slic
import torch

def segment_one(ident):
    cache=Path('/app/cache/segments');out=cache/f'{ident}.npz'
    if out.exists():return ident
    x=np.load(f'/app/cache/features/{ident}.npy').astype(np.float32)
    small=x.reshape(27,14,128,128)[[1,7,10,13,16,19,22,25]][:,[2,6,8,10]].reshape(-1,128,128)
    seg=slic(small.transpose(1,2,0),n_segments=196,compactness=.1,start_label=0,convert2lab=False,sigma=.5,channel_axis=-1)
    n=int(seg.max())+1;flat=seg.ravel();count=np.bincount(flat,minlength=n)
    feat=np.stack([np.bincount(flat,weights=z,minlength=n)/count for z in x.reshape(378,-1)],1)
    p=np.load(f'/app/pseudo/neural1/{ident}.npy').astype(np.float32)
    probs=np.stack([np.bincount(flat,weights=z,minlength=n)/count for z in p.reshape(19,-1)],1)
    target=np.full(n,-1,np.int32)
    lab=Path(f'/app/data/train/labels/{ident}.png')
    if lab.exists():
        y=np.array(Image.open(lab)).ravel()
        hist=np.bincount(flat*20+y,minlength=n*20).reshape(n,20)
        valid=hist[:,:19].sum(1);cls=hist[:,:19].argmax(1)
        purity=hist[np.arange(n),cls]/np.maximum(valid,1)
        good=(purity>.8)&(valid/count>.7)
        target[good]=cls[good]
    np.savez(out,segments=seg.astype(np.int16),features=feat.astype(np.float32),probs=probs.astype(np.float32),target=target,count=count)
    return ident

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=24);ap.add_argument('--device',default='cuda:2');ap.add_argument('--out',default='/app/pseudo/graph1')
    ap.add_argument('--base',default='/app/pseudo/neural1')
    ap.add_argument('--balance',action='store_true');ap.add_argument('--label-boost',type=float,default=1.)
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;start=time.time()
    ids=sorted(p.stem for p in Path('/app/cache/features').glob('*.npy'));Path('/app/cache/segments').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(segment_one,ids),1):
            if i%100==0:print('segments',i,'seconds',time.time()-start,flush=True)
    records=[np.load(f'/app/cache/segments/{k}.npz') for k in ids]
    sizes=[len(r['features']) for r in records];feat=np.concatenate([r['features'] for r in records]);target=np.concatenate([r['target'] for r in records])
    if args.base=='/app/pseudo/neural1':probs=np.concatenate([r['probs'] for r in records])
    else:
        prob_list=[]
        for ident,r,n in zip(ids,records,sizes):
            pp=np.load(Path(args.base)/f'{ident}.npy').astype(np.float32).reshape(19,-1)
            ss=r['segments'].ravel();ct=np.bincount(ss,minlength=n)
            prob_list.append(np.stack([np.bincount(ss,weights=z,minlength=n)/ct for z in pp],1))
        probs=np.concatenate(prob_list).astype(np.float32)
    x=torch.from_numpy(feat).to(args.device);x-=x.mean(0);cov=x.T@x/len(x);val,vec=torch.linalg.eigh(cov)
    d=96;x=x@vec[:,-d:]/val[-d:].clamp_min(.002).pow(.2)
    norms=(x*x).sum(1);neighbors=[];distances=[]
    for i in range(0,len(x),512):
        dist=(norms[i:i+512,None]+norms[None]-2*x[i:i+512]@x.T).clamp_min_(0)
        dd,nn=dist.topk(25,dim=1,largest=False);neighbors.append(nn[:,1:]);distances.append(dd[:,1:])
        if i%25600==0:print('neighbors',i,len(x),'seconds',time.time()-start,flush=True)
    nn=torch.cat(neighbors);dd=torch.cat(distances)
    q=torch.from_numpy(probs).to(args.device);anchor=torch.from_numpy(target).long().to(args.device);has=anchor>=0
    weights=torch.exp(-dd/dd[:,-1:].clamp_min(.01)*2)
    weights=weights*torch.where(has[nn],args.label_boost,1.)
    weights/=weights.sum(1,keepdim=True)
    q[has]=torch.nn.functional.one_hot(anchor[has],19).float()*.98+.02/19
    base=q.clone();f=q.clone()
    # Teacher confidence supplies a local anchor; labelled fragments are clamped.
    conf=base.max(1).values
    alpha=(.9-.35*(conf-.4).clamp(0,.6))[:,None]
    for it in range(80):
        nf=torch.zeros_like(f)
        for j in range(nn.shape[1]):nf+=f[nn[:,j]]*weights[:,j,None]
        f=alpha*nf+(1-alpha)*base;f[has]=base[has]
    if args.balance:
        area=torch.from_numpy(np.concatenate([r['count'] for r in records]).astype(np.float32)).to(args.device)
        prior=(base*area[:,None]).sum(0)/area.sum()
        f=f.clamp_min(1e-7)**2
        for _ in range(100):
            f/=f.sum(1,keepdim=True)
            mass=(f*area[:,None]).sum(0)/area.sum()
            f*=prior/mass.clamp_min(1e-10)
        f/=f.sum(1,keepdim=True);f[has]=base[has]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);offset=0
    for ident,r,n in zip(ids,records,sizes):
        fp=f[offset:offset+n].cpu().numpy();offset+=n
        propagated=fp[r['segments']].transpose(2,0,1)
        original=np.load(Path(args.base)/f'{ident}.npy').astype(np.float32)
        p=.7*propagated+.3*original;p/=p.sum(0,keepdims=True)
        np.save(out/f'{ident}.npy',p.astype(np.float16))
    print('finished',len(x),'nodes',time.time()-start,flush=True)

if __name__=='__main__':main()
