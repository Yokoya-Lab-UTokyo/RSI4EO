"""Four-GPU tiled inference. Only input pairs and trained neural networks are used."""
import os,sys,json,argparse,time,math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
import torch.multiprocessing as mp
from net import BrightNet

EVENTS=['bata-explosion','beirut-explosion','congo-volcano','haiti-earthquake','hawaii-wildfire','la_palma-volcano','libya-flood','marshall-wildfire','mexico-hurricane','morocco-earthquake','myanmar-hurricane','noto-earthquake','turkey-earthquake','ukraine-conflict']
class Pairs(Dataset):
    def __init__(self,root,names,geo=False):
        self.root=Path(root);self.names=names;self.geo=geo
        if geo:self.geo_stats=json.load(open('geo_stats.json'))
    def __len__(self):return len(self.names)
    def __getitem__(self,i):
        n=self.names[i]
        with Image.open(self.root/'pre'/(n+'.tif')) as im:a=np.array(im)
        with Image.open(self.root/'post'/(n+'.tif')) as im:b=np.array(im)
        if a.ndim==2:a=np.repeat(a[:,:,None],3,2)
        if b.ndim==3:b=b[:,:,0]
        x=np.concatenate([a[:,:,:3],b[:,:,None]],axis=-1)
        e=n.rsplit('_',1)[0];e=EVENTS.index(e) if e in EVENTS else 14
        x=x.astype(np.float32)/255
        if self.geo:
            import rasterio
            from pyproj import Transformer
            from dataset import coordinate_grid
            with rasterio.open(self.root/'pre'/(n+'.tif')) as src:
                transform=Transformer.from_crs(src.crs,'EPSG:3857',always_xy=True)
                coords=[transform.transform(*(src.transform*xy)) for xy in [(0,0),(1024,0),(0,1024)]]
            row={'name':n,'geo':coords}
            xy=coordinate_grid(row,self.geo_stats,0,0,1024,1024)
            x=np.concatenate([x,xy],axis=-1)
        return torch.from_numpy(x.transpose(2,0,1).copy()),e,n

def positions(n,size,stride):
    if n<=size:return [0]
    count=math.ceil((n-size)/stride)+1
    return [round(i*(n-size)/(count-1)) for i in range(count)]

@torch.inference_mode()
def infer_model(model,x,event,size=640,stride=384,tta=2,batch=4,augment_batch=0):
    _,_,h,w=x.shape;ph=max(0,size-h);pw=max(0,size-w)
    if ph or pw:x=F.pad(x,(0,pw,0,ph),mode='reflect')
    hh,ww=x.shape[-2:];ys=positions(hh,size,stride);xs=positions(ww,size,stride)
    coords=[(y,z) for y in ys for z in xs]
    win=torch.hann_window(size,periodic=False,device=x.device).clamp_min(.05)
    win=(win[:,None]*win[None,:])[None,None]
    acc=torch.zeros((1,4,hh,ww),device=x.device);den=torch.zeros((1,1,hh,ww),device=x.device)
    for st in range(0,len(coords),batch):
        sub=coords[st:st+batch];xx=torch.cat([x[:,:,a:a+size,b:b+size] for a,b in sub])
        cache=getattr(model,'_prefix_cache',None)
        tag=(h,w,size,stride,tta,batch,augment_batch,st)
        probs=0;combined=None
        if augment_batch:
            augmented=[]
            for t in range(tta):
                flip=t%4;dims=[] if flip==0 else [-1] if flip==1 else [-2] if flip==2 else [-2,-1]
                aug=xx.transpose(-2,-1) if t>=4 else xx
                augmented.append(aug.flip(dims) if dims else aug)
            combined=[]
            for chunk,aug in enumerate(torch.cat(augmented).split(augment_batch)):
                if cache is not None:cache.key=(tag,'batch',chunk)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(aug.to(memory_format=torch.channels_last),event.expand(len(aug)))
                combined.append(logits.float().softmax(1))
            combined=torch.cat(combined).reshape(tta,len(sub),4,size,size)
        for t in range(tta):
            flip=t%4
            dims=[] if flip==0 else [-1] if flip==1 else [-2] if flip==2 else [-2,-1]
            if combined is None:
                aug=xx.transpose(-2,-1) if t>=4 else xx
                if dims:aug=aug.flip(dims)
                if cache is not None:cache.key=(tag,'single',t)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(aug.to(memory_format=torch.channels_last),event.expand(len(sub)))
                if dims:logits=logits.flip(dims)
                if t>=4:logits=logits.transpose(-2,-1)
                prob=logits.float().softmax(1)
            else:
                prob=combined[t]
                if dims:prob=prob.flip(dims)
                if t>=4:prob=prob.transpose(-2,-1)
            probs=probs+prob/tta
        for j,(a,b) in enumerate(sub):
            acc[:,:,a:a+size,b:b+size]+=probs[j:j+1]*win
            den[:,:,a:a+size,b:b+size]+=win
    return (acc/den)[:,:,:h,:w]

@torch.inference_mode()
def predict_spec(model,x,event,spec,config):
    sigma=spec.get('sar_blur',config.get('sar_blur',0.))
    if sigma:
        axis=torch.arange(-2,3,device=x.device,dtype=x.dtype)
        kernel=torch.exp(-.5*(axis/sigma).square());kernel=kernel/kernel.sum()
        kernel=(kernel[:,None]*kernel[None,:])[None,None]
        radar=x[:,3:4];valid=(radar>0).to(x.dtype)
        smoothed=F.conv2d(radar,kernel,padding=2)/F.conv2d(valid,kernel,padding=2).clamp_min(1e-6)
        x=x.clone();x[:,3:4]=smoothed*valid
    scales=spec.get('scales',config.get('scales',[1.]))
    p=0
    for scale in scales:
        xx=x if scale==1 else F.interpolate(x,size=(round(x.shape[-2]*scale/32)*32,round(x.shape[-1]*scale/32)*32),mode='bilinear',align_corners=False)
        pp=infer_model(model,xx,event,size=spec.get('size',config.get('size',640)),stride=spec.get('stride',config.get('stride',384)),tta=spec.get('tta',config.get('tta',2)),batch=config.get('batch',4),augment_batch=spec.get('augment_batch',config.get('augment_batch',0)))
        if pp.shape[-2:]!=x.shape[-2:]:pp=F.interpolate(pp,size=x.shape[-2:],mode='bilinear',align_corners=False)
        p=p+pp/len(scales)
    if spec.get('zero_optical',False) or spec.get('zero_both',False):
        missing=x[:,:3].amax(1,keepdim=True)==0
        if spec.get('zero_both',False):missing=missing&(x[:,3:4]==0)
        background=torch.zeros_like(p);background[:,:1]=1
        p=torch.where(missing,background,p)
    return p

def mix_building(probs,building_probs,spec):
    """Blend a trained footprint prediction while preserving damage probabilities."""
    fg=1-probs[:,:1]
    building=1-building_probs[:,:1]
    odds=spec.get('odds',1.)
    building=building*odds/(1-building+building*odds).clamp_min(1e-7)
    combined=torch.lerp(fg,building,spec.get('alpha',.5))
    conditional=probs[:,1:]/fg.clamp_min(1e-7)
    return torch.cat([1-combined,combined*conditional],1)

def ensemble_weights(specs,event_name):
    """Optional event mixtures fitted on the provided training holdout."""
    return [s.get('event_weights',{}).get(event_name,s.get('weight',1.)) for s in specs]

@torch.inference_mode()
def worker(rank,world,args,config,names):
    torch.set_num_threads(3);torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    device=torch.device('cuda',rank);models=[]
    cache=None
    if config.get('prefix_cache',False):
        from prefix_cache import DinoPrefixCache
        cache=DinoPrefixCache()
    for spec in config['models']:
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False,mmap=True)
        model=BrightNet(**ck['config'],pretrained=False)
        if cache is not None:cache.register(model,ck['model'])
        model.load_state_dict(ck['model']);model=model.to(device,memory_format=torch.channels_last).eval()
        model.geo_strength=spec.get('geo_strength',model.geo_strength)
        model.loc_blend=spec.get('loc_blend',0.)
        models.append((model,spec));del ck
    building_model=None
    if config.get('building_model'):
        spec=config['building_model']
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False,mmap=True)
        building_model=BrightNet(**ck['config'],pretrained=False)
        if cache is not None:cache.register(building_model,ck['model'])
        building_model.load_state_dict(ck['model']);building_model.to(device,memory_format=torch.channels_last).eval();del ck
    if cache is not None:print('Shared optical prefix enabled for',cache.finalize(),'models',flush=True)
    refiner=None
    if config.get('roi'):
        from roi_infer import RegionRefiner
        refiner=RegionRefiner(config['roi'],device)
    rejector=None
    if config.get('background_roi'):
        from roi_infer import RegionRefiner
        rejector=RegionRefiner(config['background_roi'],device)
    ds=Pairs(args.input,names[rank::world],geo=any(m.geo for m,s in models) or refiner is not None or rejector is not None);loader=DataLoader(ds,batch_size=1,num_workers=2,pin_memory=True)
    started=time.time()
    for idx,(x,event,ns) in enumerate(loader):
        if cache is not None:cache.clear()
        x=x.to(device,non_blocking=True);event=event.to(device)
        event_name=EVENTS[event.item()] if event.item()<14 else ''
        weights=ensemble_weights([s for _,s in models],event_name)
        probs=0;total=sum(weights)
        for (model,spec),weight in zip(models,weights):
            if weight==0:continue
            p=predict_spec(model,x,event,spec,config)
            probs=probs+p*(weight/total)
        if building_model is not None:
            spec=config['building_model']
            probs=mix_building(probs,predict_spec(building_model,x,event,spec,config),spec)
        if refiner is not None:probs=refiner(x,event,probs,event_name)
        if rejector is not None:probs=rejector(x,event,probs,event_name)
        cw=config.get('event_class_weights',{}).get(event_name,config.get('class_weights',[1,1,1,1]))
        multipliers=torch.tensor(cw,device=device)[None,:,None,None]
        if config.get('object_pool',0):
            from calibrate import pool_objects
            pp=pool_objects(probs[0].cpu().numpy(),config['object_pool'],config.get('object_max_area',16000),config.get('object_threshold'),config.get('object_split_radius',0))
            probs=torch.from_numpy(pp).to(device)[None]
        if 'building_threshold' in config:
            prediction=(probs[:,1:]*multipliers[:,1:]).argmax(1)+1
            prediction=torch.where(probs[:,1:].sum(1)>=config['building_threshold'],prediction,0)
        else:prediction=(probs*multipliers).argmax(1)
        mask=prediction[0].byte().cpu().numpy()
        Image.fromarray(mask).save(Path(args.output)/(ns[0]+'.png'))
        if (idx+1)%10==0 or idx==0:print(f'GPU {rank}: {idx+1}/{len(ds)} masks, {time.time()-started:.1f}s',flush=True)
    print(f'GPU {rank} finished {len(ds)} masks in {time.time()-started:.1f}s',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--config',default='ensemble.json');ap.add_argument('--gpus',type=int,default=4);args=ap.parse_args()
    config=json.load(open(args.config));root=Path(args.input)
    names=sorted(p.stem for p in (root/'pre').glob('*.tif') if (root/'post'/p.name).exists())
    Path(args.output).mkdir(parents=True,exist_ok=True)
    world=min(args.gpus,torch.cuda.device_count(),len(names))
    if world<1:raise RuntimeError('CUDA GPU and at least one optical/SAR pair are required')
    if world==1:worker(0,1,args,config,names)
    else:mp.spawn(worker,args=(world,args,config,names),nprocs=world,join=True)
    print('Completed',len(names),'masks.',flush=True)
if __name__=='__main__':main()
