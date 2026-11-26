"""Batched neural canopy inference; independent shards use the available GPUs."""
import argparse,json,os,time,warnings,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from canopy_model import CanopyDINO
from model import EfficientNetFPN
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)
cv2.setNumThreads(0)

class Images(Dataset):
    def __init__(self,files):self.files=files
    def __len__(self):return len(self.files)
    def __getitem__(self,i):
        p=self.files[i]
        with rasterio.open(p) as f:x=f.read()
        return torch.from_numpy(x),p.stem

def load_model(spec,device):
    if spec.get('type','dino')=='starter':
        model=EfficientNetFPN(pretrained=False)
        model.load_state_dict(torch.load(spec['path'],map_location='cpu',weights_only=True))
    else:
        ckpt=torch.load(spec['path'],map_location='cpu',weights_only=False)
        model=CanopyDINO(pretrained=False,**ckpt['config']);model.load_state_dict(ckpt['model'])
        if spec.get('rope_scale',1.)!=1.:
            with torch.no_grad():model.encoder.rope_embeddings.inv_freq.mul_(spec['rope_scale'])
    return model.to(device).eval().requires_grad_(False)

def transform(x,k):
    if k>=4:x=x.transpose(-2,-1)
    if k%4==1:x=x.flip(-1)
    elif k%4==2:x=x.flip(-2)
    elif k%4==3:x=x.flip((-2,-1))
    return x

def inverse(x,k):
    if k%4==1:x=x.flip(-1)
    elif k%4==2:x=x.flip(-2)
    elif k%4==3:x=x.flip((-2,-1))
    if k>=4:x=x.transpose(-2,-1)
    return x

def spatial_predict(model,x,window=0,stride=0):
    kwargs={'scene_embedding':model.encode_scene(x)} if getattr(model,'scene_context',False) else {}
    if not window or window>=x.shape[-1]:return model(x,**kwargs).float()
    h,w=x.shape[-2:]
    ny=math.ceil((h-window)/stride)+1 if stride else math.ceil(h/window)
    nx=math.ceil((w-window)/stride)+1 if stride else math.ceil(w/window)
    ys=np.linspace(0,h-window,ny).round().astype(int).tolist()
    xs=np.linspace(0,w-window,nx).round().astype(int).tolist()
    taper=torch.hann_window(window,periodic=False,device=x.device).clamp_min(.05)
    weight=taper[:,None]*taper[None,:]
    sums=torch.zeros((x.shape[0],h,w),device=x.device);counts=torch.zeros((h,w),device=x.device)
    for top in ys:
        for left in xs:
            p=model(x[:,:,top:top+window,left:left+window],**kwargs).float()
            sums[:,top:top+window,left:left+window]+=p*weight
            counts[top:top+window,left:left+window]+=weight
    return sums/counts

def predict_member(model,x,spec,cfg):
    tta=spec.get('tta',cfg.get('tta',[0]));scales=spec.get('scales',cfg.get('scales',[1.]))
    original_h,original_w=x.shape[-2:];halo=spec.get('halo',0)
    if halo:x=F.pad(x,(halo,halo,halo,halo),mode='reflect')
    h,w=x.shape[-2:];pred=torch.zeros((x.shape[0],h,w),device=x.device)
    reduce=spec.get('tta_reduce',cfg.get('tta_reduce','mean'));members=[]
    for scale in scales:
        xx=x if scale==1 else F.interpolate(x,size=(int(round(h*scale/32))*32,int(round(w*scale/32))*32),mode='bilinear',align_corners=False)
        for k in tta:
            tx=transform(xx,k)
            if spec.get('type')=='starter':tx=(tx*255.-124.)/124.
            with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.device.type=='cuda'):
                p=spatial_predict(model,tx,spec.get('window',cfg.get('window',0)),spec.get('stride',cfg.get('stride',0)))
            p=inverse(p,k)
            if p.shape[-2:]!=(h,w):p=F.interpolate(p[:,None],size=(h,w),mode='bilinear',align_corners=False)[:,0]
            if reduce=='median':members.append(p)
            else:pred+=p/(len(tta)*len(scales))
    if members:
        ordered=torch.stack(members).sort(dim=0).values;n=len(members)
        pred=(ordered[(n-1)//2]+ordered[n//2])*.5
    return pred[:,halo:halo+original_h,halo:halo+original_w] if halo else pred

def write_png(p,a):
    ok=cv2.imwrite(str(p),a,[cv2.IMWRITE_PNG_COMPRESSION,2])
    if not ok:raise RuntimeError(f'Could not write {p}')

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='inference.json');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    if torch.cuda.is_available():torch.cuda.set_device(args.rank%torch.cuda.device_count());device='cuda'
    else:device='cpu'
    cfg=json.loads(Path(args.config).read_text());out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    files=sorted(Path(args.input).glob('*.tif'))[args.rank::args.world]
    models=[load_model(s,device) for s in cfg['models']];total_weight=sum(s.get('weight',1) for s in cfg['models'])
    dl=DataLoader(Images(files),batch_size=cfg.get('batch',args.batch),num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    tta=cfg.get('tta',[0]);started=time.time();done=0
    with ThreadPoolExecutor(4) as writers:
        pending=[]
        for x,names in dl:
            x=x.to(device,non_blocking=True).float()/255.;h,w=x.shape[-2:]
            x=F.pad(x,(0,-w%32,0,-h%32),mode='reflect')
            pred=torch.zeros((len(names),x.shape[-2],x.shape[-1]),device=device)
            for model,spec in zip(models,cfg['models']):
                p=predict_member(model,x,spec,cfg)
                pred.add_(p,alpha=spec.get('weight',1)/total_weight)
            pred=pred[:,:h,:w]*cfg.get('scale',1.)+cfg.get('bias',0.)
            arr=(pred.clamp(0,60)*10).round().to(torch.int16).cpu().numpy().astype(np.uint16)
            for name,a in zip(names,arr):pending.append(writers.submit(write_png,out/f'{name}.png',a))
            if len(pending)>64:
                for future in pending:future.result()
                pending=[]
            done+=len(names)
            if done%200<len(names):print(f'GPU {args.rank}: {done}/{len(files)} tiles in {time.time()-started:.1f}s',flush=True)
        for f in pending:f.result()
    print(f'GPU {args.rank}: wrote {done} maps in {time.time()-started:.1f}s',flush=True)

if __name__=='__main__':main()
