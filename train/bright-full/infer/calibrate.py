"""Choose probability calibration and optional object pooling using training holdout only."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import cv2
cv2.setNumThreads(0)

def iou(cm):
    d=np.diag(cm);v=d/(cm.sum(0)+cm.sum(1)-d).clip(1)
    return float(v.mean()),v.tolist()

def building_components(probs,threshold=None,split_radius=0):
    foreground=(probs.argmax(0)>0 if threshold is None else probs[1:].sum(0)>=threshold).astype(np.uint8)
    n,labels,stats,centers=cv2.connectedComponentsWithStats(foreground,8)
    if split_radius:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*split_radius+1,2*split_radius+1))
        core=cv2.erode(foreground,kernel)
        if core.any():
            _,nearest=cv2.distanceTransformWithLabels(1-core,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_CCOMP)
            count=int(nearest.max())+1
            owner=np.zeros(count,np.int32)
            np.maximum.at(owner,nearest[core>0],labels[core>0])
            no_core=np.ones(n,bool);no_core[owner]=False;no_core[0]=False
            # Separate narrow connections without joining disconnected buildings.
            separate=np.where(owner[nearest]==labels,nearest,0)
            labels=np.where(no_core[labels],labels+count,separate).astype(np.int32)
            labels[foreground==0]=0
            return labels,np.bincount(labels.ravel())
    return labels,stats[:,cv2.CC_STAT_AREA]

def pool_objects(probs,alpha=.5,max_area=16000,threshold=None,split_radius=0):
    labels,size=building_components(probs,threshold,split_radius)
    n=len(size)
    # Pool neural damage probabilities within each predicted building component.
    valid=(size>=12)&(size<=max_area);valid[0]=False
    den=np.bincount(labels.ravel(),weights=probs[1:].sum(0).ravel(),minlength=n).clip(1e-7)
    fg=probs[1:].sum(0)
    out=probs.copy()
    for k in range(1,4):
        avg=np.bincount(labels.ravel(),weights=probs[k].ravel(),minlength=n)/den
        avg=(avg[labels]*fg)
        out[k]=np.where(valid[labels],(1-alpha)*probs[k]+alpha*avg,probs[k])
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('probs');ap.add_argument('--other');ap.add_argument('--blend',type=float,default=.5);ap.add_argument('--pool',type=float,default=0);ap.add_argument('--max-area',type=int,default=16000);ap.add_argument('--stride',type=int,default=2);ap.add_argument('--out');args=ap.parse_args()
    rows=[r for r in json.load(open('train_meta.json'))['samples'] if r['val']]
    candidates=[[bg,1.,d,dest] for bg in [.85,1.,1.15,1.3] for d in [.65,.8,1.,1.2,1.4] for dest in [.65,.8,1.,1.2,1.4]]
    weights=torch.tensor(candidates,device='cuda')[:,:,None,None]
    cms=torch.zeros(len(candidates),16,dtype=torch.int64,device='cuda');start=time.time()
    for j,r in enumerate(rows):
        p=np.load(Path(args.probs)/(r['name']+'.npy')).astype(np.float32)
        if args.other:p=p*(1-args.blend)+np.load(Path(args.other)/(r['name']+'.npy')).astype(np.float32)*args.blend
        if args.pool:p=pool_objects(p,args.pool,args.max_area)
        p=torch.from_numpy(p[:,::args.stride,::args.stride].copy()).cuda()
        a=np.load('/app/cache/bright/'+r['name']+'.npy',mmap_mode='r')
        y=torch.from_numpy(np.array(a[::args.stride,::args.stride,4],dtype=np.int64)).cuda()
        for st in range(0,len(candidates),20):
            pred=(p[None]*weights[st:st+20]).argmax(1)
            codes=(4*y[None]+pred+torch.arange(len(pred),device='cuda')[:,None,None]*16).ravel()
            cms[st:st+len(pred)]+=torch.bincount(codes,minlength=len(pred)*16).reshape(-1,16)
        if j%40==0:print('calibrate',j,round(time.time()-start,1),flush=True)
    cms=cms.cpu().numpy().reshape(-1,4,4)
    results=[{'weights':w,'miou':iou(c)[0],'iou':iou(c)[1]} for w,c in zip(candidates,cms)]
    results.sort(key=lambda r:r['miou'],reverse=True)
    print(json.dumps(results[:12],indent=2))
    if args.out:Path(args.out).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
