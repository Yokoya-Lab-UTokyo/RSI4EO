"""Training-only parcel graph with all small labelled parcels retained as anchors."""
import argparse,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch

def extract(task):
    ident,cache,base,embedding=task
    old=np.load(f'/app/cache/segments/{ident}.npz')
    seg=old['segments'];n=int(seg.max())+1;flat=seg.ravel();count=np.bincount(flat,minlength=n)
    x=np.load(Path(cache)/f'{ident}.npy').astype(np.float32).reshape(378,-1)
    if embedding:
        emb=np.load(Path(embedding)/f'{ident}.npy').astype(np.float32).reshape(-1,128*128)
        x=np.concatenate([x,emb*2],axis=0)
    feat=np.stack([np.bincount(flat,weights=z,minlength=n)/count for z in x],1)
    p=np.load(Path(base)/f'{ident}.npy').astype(np.float32).reshape(19,-1)
    prob=np.stack([np.bincount(flat,weights=z,minlength=n)/count for z in p],1)
    anchors=[];classes=[];areas=[]
    lp=Path('/app/data/train/labels')/f'{ident}.png'
    if lp.exists():
        y=np.array(Image.open(lp))
        for c in range(19):
            cc,nb=label(y==c)
            for k in range(1,nb+1):
                mask=(cc==k);area=mask.sum()
                if area<3:continue
                # One parcel prototype, plus local prototypes to preserve within-field variation.
                anchors.append(x[:,mask.ravel()].mean(1));classes.append(c);areas.append(area)
                if area>40:
                    yy,xx=np.where(mask)
                    for by in range(yy.min(),yy.max()+1,12):
                        for bx in range(xx.min(),xx.max()+1,12):
                            local=np.zeros_like(mask);local[by:by+12,bx:bx+12]=mask[by:by+12,bx:bx+12]
                            if local.sum()<12:continue
                            anchors.append(x[:,local.ravel()].mean(1));classes.append(c);areas.append(local.sum())
    return ident,feat.astype(np.float32),prob.astype(np.float32),old['target'],count,np.array(anchors,np.float32).reshape(-1,x.shape[0]),np.array(classes),np.array(areas)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='/app/cache/features2');ap.add_argument('--base',default='/app/pseudo/neural4')
    ap.add_argument('--out',default='/app/pseudo/graph5');ap.add_argument('--device',default='cuda:2');ap.add_argument('--workers',type=int,default=24)
    ap.add_argument('--label-boost',type=float,default=10.);ap.add_argument('--mix',type=float,default=.5)
    ap.add_argument('--embedding',default='')
    args=ap.parse_args();start=time.time();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    ids=sorted(p.stem for p in Path(args.cache).glob('*.npy'))
    with ProcessPoolExecutor(args.workers) as pool:r=list(pool.map(extract,[(i,args.cache,args.base,args.embedding) for i in ids]))
    sizes=[len(z[1]) for z in r];nbase=sum(sizes)
    feat=np.concatenate([z[1] for z in r]+[z[5] for z in r]);extra_labels=np.concatenate([z[6] for z in r]).astype(int)
    target=np.concatenate([z[3] for z in r]+[extra_labels]);area=np.concatenate([z[4] for z in r]+[z[7] for z in r])
    probs=np.concatenate([z[2] for z in r]+[np.eye(19,dtype=np.float32)[extra_labels]])
    patch=np.concatenate([np.repeat(np.arange(len(r)),sizes),np.concatenate([np.full(len(z[5]),i) for i,z in enumerate(r)])])
    print('graph nodes',len(feat),'added anchors',np.bincount(extra_labels,minlength=19),'seconds',time.time()-start,flush=True)
    x=torch.tensor(feat,device=args.device);x-=x.mean(0);cov=x.T@x/len(x);val,vec=torch.linalg.eigh(cov)
    x=x@vec[:,-112:]/val[-112:].clamp_min(.002).pow(.25)
    norm=(x*x).sum(1);group=torch.tensor(patch,device=args.device);neighbors=[];distances=[]
    for i in range(0,len(x),512):
        dist=(norm[i:i+512,None]+norm[None]-2*x[i:i+512]@x.T).clamp_min_(0)
        dist.masked_fill_(group[i:i+512,None]==group[None],1e10)
        dd,nn=dist.topk(32,dim=1,largest=False);neighbors.append(nn);distances.append(dd)
    nn=torch.cat(neighbors);dd=torch.cat(distances)
    anchor=torch.tensor(target,device=args.device,dtype=torch.long);has=anchor>=0
    weights=torch.exp(-dd/dd[:,-1:].clamp_min(.01)*2)*torch.where(has[nn],args.label_boost,1.)
    weights/=weights.sum(1,keepdim=True)
    base=torch.tensor(probs,device=args.device);base[has]=torch.nn.functional.one_hot(anchor[has],19).float()*.98+.02/19
    f=base.clone();alpha=(.85-.3*(base.max(1).values-.4).clamp(0,.6))[:,None]
    for it in range(80):
        nf=sum(f[nn[:,j]]*weights[:,j,None] for j in range(32))
        f=alpha*nf+(1-alpha)*base;f[has]=base[has]
    # Preserve teacher class proportions rather than letting large classes absorb the graph.
    ar=torch.tensor(area,device=args.device,dtype=torch.float32)
    prior=(base[:nbase]*ar[:nbase,None]).sum(0)/ar[:nbase].sum();f=f.clamp_min(1e-7)**1.7
    for _ in range(80):
        f/=f.sum(1,keepdim=True);mass=(f[:nbase]*ar[:nbase,None]).sum(0)/ar[:nbase].sum();f*=prior/mass.clamp_min(1e-10)
    f/=f.sum(1,keepdim=True);f[has]=base[has]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);offset=0
    for ident,n in zip(ids,sizes):
        seg=np.load(f'/app/cache/segments/{ident}.npz')['segments']
        fp=f[offset:offset+n].cpu().numpy();offset+=n
        original=np.load(Path(args.base)/f'{ident}.npy').astype(np.float32)
        p=args.mix*fp[seg].transpose(2,0,1)+(1-args.mix)*original;p/=p.sum(0,keepdims=True)
        np.save(out/f'{ident}.npy',p.astype(np.float16))
    print('finished',time.time()-start,flush=True)

if __name__=='__main__':main()
