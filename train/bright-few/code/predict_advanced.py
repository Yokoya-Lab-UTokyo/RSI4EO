"""Batched, multidevice inference for the trained multimodal segmentation models."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from advanced_data import read_sample
from advanced_model import AdvancedNet,EVENTS

def transform(x,k):
    if k>=4: x=x.transpose(-1,-2)
    if k%4&1: x=x.flip(-1)
    if k%4&2: x=x.flip(-2)
    return x

def inverse(x,k):
    if k%4&2:x=x.flip(-2)
    if k%4&1:x=x.flip(-1)
    if k>=4:x=x.transpose(-1,-2)
    return x

def predict_prob(model,x,event,spec,dino_feats=None):
    tile=spec.get('tile',0)
    if not tile or max(x.shape[-2:])<=tile:
        return model(x,event,dino_feats=dino_feats).float().softmax(1)
    h,w=x.shape[-2:];stride=spec.get('stride',tile//2)
    tops=list(range(0,max(1,h-tile+1),stride))
    lefts=list(range(0,max(1,w-tile+1),stride))
    if tops[-1]!=h-tile:tops.append(h-tile)
    if lefts[-1]!=w-tile:lefts.append(w-tile)
    coords=[(t,l) for t in tops for l in lefts]
    acc=torch.zeros(1,4,h,w,device=x.device);den=torch.zeros(1,1,h,w,device=x.device)
    win=torch.hann_window(tile,periodic=False,device=x.device).clamp_min(.05)
    win=(win[:,None]*win[None,:])[None,None]
    for start in range(0,len(coords),8):
        batch=coords[start:start+8]
        crops=torch.cat([x[:,:,t:t+tile,l:l+tile] for t,l in batch])
        ps=model(crops,event.expand(len(batch))).float().softmax(1)
        for (t,l),p4 in zip(batch,ps):
            acc[:,:,t:t+tile,l:l+tile]+=p4[None]*win
            den[:,:,t:t+tile,l:l+tile]+=win
    return acc/den.clamp_min(1e-6)

def split_components(cc,stats,min_area=64,erosion=1):
    """Partition narrow connections without changing the neural footprint mask."""
    from scipy.ndimage import distance_transform_edt
    groups=cc.copy();next_id=len(stats);kernel=np.ones((3,3),np.uint8)
    for j,(left,top,width,height,area) in enumerate(stats):
        if j==0 or not min_area<=area<30000:continue
        region=(cc[top:top+height,left:left+width]==j)
        core=cv2.erode(region.astype(np.uint8),kernel,iterations=erosion,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        count,labels=cv2.connectedComponents(core,connectivity=8)
        sizes=np.bincount(labels.ravel(),minlength=count)
        keep=np.flatnonzero(sizes>=max(4,min_area//4));keep=keep[keep>0]
        if len(keep)<2:continue
        lookup=np.zeros(count,dtype=np.int32);lookup[keep]=np.arange(1,len(keep)+1)
        cores=lookup[labels]
        nearest=distance_transform_edt(cores==0,return_distances=False,return_indices=True)
        fill=cores[nearest[0],nearest[1]]
        target=groups[top:top+height,left:left+width]
        target[region]=next_id+fill[region]-1;next_id+=len(keep)
    return groups,next_id

def postprocess(prob,min_area=0,smooth=False,building_threshold=None,component_erosion=0):
    if building_threshold is None:mask=prob.argmax(0).astype(np.uint8)
    else:
        pb=prob[1:].sum(0)/prob.sum(0).clip(1e-6)
        mask=np.where(pb>building_threshold,prob[1:].argmax(0)+1,0).astype(np.uint8)
    if min_area or smooth:
        n,cc,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8),8)
        areas=stats[:,cv2.CC_STAT_AREA]
        if smooth:
            groups,count=split_components(cc,stats,min_area,component_erosion) if component_erosion else (cc,n)
            sums=np.stack([np.bincount(groups.ravel(),weights=prob[c].ravel(),minlength=count) for c in (1,2,3)])
            cls=sums.argmax(0).astype(np.uint8)+1
            cls[0]=0
            replace=(areas<30000)&(areas>=min_area)
            mask=np.where(replace[cc],cls[groups],mask).astype(np.uint8)
        if min_area:mask[areas[cc]<min_area]=0
    return mask

def refine_pseudo(prob,min_area=64,component_erosion=0,building_threshold=None):
    prob=prob/(prob.sum(0,keepdims=True).clip(1e-6))
    mask=prob.argmax(0)
    if component_erosion and building_threshold is not None:mask=(prob[1:].sum(0)>building_threshold).astype(np.uint8)
    n,cc,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8),8)
    areas=stats[:,cv2.CC_STAT_AREA]
    groups,count=split_components(cc,stats,min_area,component_erosion) if component_erosion else (cc,n)
    sums=np.stack([np.bincount(groups.ravel(),weights=prob[c].ravel(),minlength=count) for c in (1,2,3)])
    conditional=sums/sums.sum(0,keepdims=True).clip(1e-6)
    use=(areas>=min_area)&(areas<30000);use[0]=False
    selected=use[cc]
    foreground=(1-prob[0])
    for c in range(3):prob[c+1,selected]=(foreground*conditional[c,groups])[selected]
    small=areas<min_area;small[0]=False
    selected=small[cc]
    prob[:,selected]=0;prob[0,selected]=1
    return prob

def object_refine(model,raw,prob,event,spec):
    """Classify neural building components using their paired image crops."""
    h,w=prob.shape[-2:]
    if 'component_threshold' in spec:
        pb=prob[1:].sum(0)/prob.sum(0).clip(1e-6)
        hard=(pb>spec['component_threshold']).astype(np.uint8)
    else:hard=prob.argmax(0)
    n,cc,stats,centers=cv2.connectedComponentsWithStats((hard>0).astype(np.uint8),8)
    ids=[j for j in range(1,n) if 64<=stats[j,4]<40000]
    if not ids:return prob
    crops=[];geometries=[]
    side_output=spec.get('size',224)
    for j in ids:
        left,top,bw,bh,area=stats[j]
        side=int(np.clip(max(bw,bh)*2.1+40,96,min(h,w)))
        yy=int(np.clip(top+bh/2-side/2,0,h-side));xx=int(np.clip(left+bw/2-side/2,0,w-side))
        x=cv2.resize(raw[yy:yy+side,xx:xx+side],(side_output,side_output)).astype(np.float32)/255
        m=cv2.resize((cc[yy:yy+side,xx:xx+side]==j).astype(np.float32),(side_output,side_output))
        crops.append(np.concatenate([x,m[:,:,None]],-1).transpose(2,0,1))
        geometries.append([np.log(max(area,1))/10,np.log(side)/7])
    predictions=[]
    for start in range(0,len(ids),64):
        xx=torch.from_numpy(np.stack(crops[start:start+64])).cuda()
        gg=torch.tensor(geometries[start:start+64],device='cuda',dtype=torch.float32)
        ee=event.expand(len(xx));q=None
        for k in spec.get('tta',[0,1,2,3]):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(transform(xx,k),ee,gg).float().softmax(1)
            q=pred if q is None else q+pred
        predictions.append((q/len(spec.get('tta',[0,1,2,3]))).cpu().numpy())
    conditional=np.concatenate(predictions)
    table=np.zeros((n,3),dtype=np.float32);table[ids]=conditional
    use=np.zeros(n,dtype=bool);use[ids]=True
    chosen=use[cc];pb=prob[1:].sum(0)
    mix=spec.get('mix',.5)
    for c in range(3):
        prob[c+1,chosen]=(1-mix)*prob[c+1,chosen]+mix*(pb*table[cc,c])[chosen]
    return prob

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--manifest',default='pipeline.json');p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--save-probs',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=True
    torch.cuda.set_device(args.rank)
    manifest=json.load(open(args.manifest))
    models=[]
    for spec in manifest['models']:
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
        model=AdvancedNet(**ck['config'],pretrained=False)
        report=model.load_state_dict(ck['model'],strict=False)
        bad=[k for k in report.missing_keys if not k.startswith('dino.')]
        if bad or report.unexpected_keys:raise RuntimeError(str(report))
        model.cuda().eval()
        models.append((model,spec))
        del ck
    localizers=[]
    for spec in manifest.get('localizers',[]):
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
        model=AdvancedNet(**ck['config'],pretrained=False)
        report=model.load_state_dict(ck['model'],strict=False)
        bad=[k for k in report.missing_keys if not k.startswith('dino.')]
        if bad or report.unexpected_keys:raise RuntimeError(str(report))
        model.cuda().eval();localizers.append((model,spec));del ck
    object_models=[]
    for spec in manifest.get('object_models',[]):
        from object_model import ObjectNet
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
        om=ObjectNet(pretrained=False,**ck.get('config',{}));report=om.load_state_dict(ck['model'],strict=False)
        if any(not k.startswith('dino.') for k in report.missing_keys) or report.unexpected_keys:raise RuntimeError(str(report))
        om.cuda().eval()
        object_models.append((om,spec));del ck
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    names=sorted(p.stem for p in (Path(args.input)/'pre').glob('*.tif'))
    if args.limit:names=names[:args.limit]
    names=names[args.rank::args.world]
    t=time.time()
    for idx,name in enumerate(names):
        x,_=read_sample(args.input,name,False)
        raw=torch.from_numpy(x.transpose(2,0,1).copy()).cuda().float()[None]/255
        h,w=raw.shape[-2:]
        ev=torch.tensor([EVENTS.index(name.rsplit('_',1)[0])],device='cuda')
        raw=F.pad(raw,(0,-w%32,0,-h%32),mode='reflect')
        prob=None;total=0;foundation_cache={}
        for model,spec in models:
            for scale in spec.get('scales',[1.]):
                if scale!=1:
                    size=[max(32,int(round(v*scale/32))*32) for v in raw.shape[-2:]]
                    xs=F.interpolate(raw,size=size,mode='bilinear',align_corners=False)
                else:xs=raw
                for k in spec.get('tta',[0]):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        view=transform(xs,k);feats=None
                        if model.use_dino and not model.tune_dino and not spec.get('tile',0):
                            key=(model.foundation,scale,k)
                            if key not in foundation_cache:foundation_cache[key]=model.dino_features(view[:,:3])
                            feats=foundation_cache[key]
                        p4=predict_prob(model,view,ev,spec,dino_feats=feats)
                    p4=inverse(p4,k)
                    p4=F.interpolate(p4,size=raw.shape[-2:],mode='bilinear',align_corners=False)
                    weight=spec.get('weight',1.)/(len(spec.get('tta',[0]))*len(spec.get('scales',[1.])))
                    if prob is None:prob=p4*weight
                    else:prob+=p4*weight
                    total+=weight
        prob/=total
        if localizers:
            pb=None;loc_total=0
            for model,spec in localizers:
                for k in spec.get('tta',[0]):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        view=transform(raw,k);feats=None
                        if model.use_dino and not model.tune_dino and not spec.get('tile',0):
                            key=(model.foundation,1.,k)
                            if key not in foundation_cache:foundation_cache[key]=model.dino_features(view[:,:3])
                            feats=foundation_cache[key]
                        lp=predict_prob(model,view,ev,spec,dino_feats=feats)
                    lp=inverse(lp,k)[:,1:2]
                    weight=spec.get('weight',1.)/len(spec.get('tta',[0]))
                    pb=lp*weight if pb is None else pb+lp*weight
                    loc_total+=weight
            mix=manifest.get('localizer_weight',.5)
            pb=mix*pb/loc_total+(1-mix)*(1-prob[:,:1])
            damage=prob[:,1:]/prob[:,1:].sum(1,keepdim=True).clamp_min(1e-6)
            prob=torch.cat([1-pb,pb*damage],1)
        if object_models:
            refined=prob[0,:,:h,:w].cpu().numpy()
            for om,spec in object_models:refined=object_refine(om,x,refined,ev,spec)
            prob=torch.from_numpy(refined).cuda()[None]
        prior=torch.tensor(manifest.get('class_weights',[1,1,1,1]),device='cuda')[None,:,None,None]
        if manifest.get('conditional_calibration',False):
            pb=prob[:,1:].sum(1,keepdim=True)
            damage=prob[:,1:]*prior[:,1:]
            prob=torch.cat([prob[:,:1]*prior[:,:1],pb*damage/damage.sum(1,keepdim=True).clamp_min(1e-6)],1)
        else:prob*=prior
        if manifest.get('min_area') or manifest.get('smooth_components') or 'building_threshold' in manifest:
            mask=postprocess(prob[0,:,:h,:w].cpu().numpy(),manifest.get('min_area',0),manifest.get('smooth_components',False),manifest.get('building_threshold'),manifest.get('component_erosion',0))
        else:mask=prob[0,:,:h,:w].argmax(0).byte().cpu().numpy()
        Image.fromarray(mask).save(out/f'{name}.png')
        if args.save_probs:
            if manifest.get('refine_pseudo',False):
                q=refine_pseudo(prob[0,:,:h,:w].cpu().numpy(),manifest.get('min_area',64),manifest.get('component_erosion',0),manifest.get('building_threshold'))
                q=(q.clip(0,1)*255).round().astype(np.uint8).transpose(1,2,0)
            else:q=(prob[0,:,:h,:w].clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
            Image.fromarray(q,'RGBA').save(out/f'{name}_probs.png',compress_level=1)
        if (idx+1)%25==0:print(f'rank {args.rank}: {idx+1}/{len(names)} ({time.time()-t:.1f}s)',flush=True)
    print(f'rank {args.rank}: wrote {len(names)} masks in {time.time()-t:.1f}s',flush=True)

if __name__=='__main__':main()
