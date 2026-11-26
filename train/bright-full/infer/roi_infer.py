"""Neural damage refinement on connected regions predicted by the pixel network."""
import json, math
import cv2
import numpy as np
import torch
from roi_model import RegionClassifier

cv2.setNumThreads(0)

def component_inputs(image, coordinates, labels, stats, component, event_mean, size=256):
    x0,y0,w,h,area=map(int,stats[component])
    cx=x0+w/2;cy=y0+h/2;side=float(np.clip(max(w,h)*2+24,64,1024))
    radius=math.ceil(side*.72)+3
    left=max(0,int(cx)-radius);top=max(0,int(cy)-radius)
    right=min(image.shape[1],int(cx)+radius+1);bottom=min(image.shape[0],int(cy)+radius+1)
    patch=np.ascontiguousarray(image[top:bottom,left:right])
    mask=(labels[top:bottom,left:right]==component).astype(np.float32)
    matrix=cv2.getRotationMatrix2D((cx-left,cy-top),0,size/side)
    matrix[:,2]+=np.array([size/2-(cx-left),size/2-(cy-top)])
    patch=cv2.warpAffine(patch,matrix,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    mask=cv2.warpAffine(mask,matrix,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    # Coordinate channels hold Mercator kilometres relative to the training event mean.
    origin=coordinates[0,0].astype(np.float64)
    vx=(coordinates[0,-1].astype(np.float64)-origin)/(image.shape[1]-1)
    vy=(coordinates[-1,0].astype(np.float64)-origin)/(image.shape[0]-1)
    center=origin+(cx-.5)*vx+(cy-.5)*vy
    abs_y=center[1]*1000+event_mean[1]
    gsd=np.linalg.norm(vx)*1000/math.cosh(abs_y/6378137.)
    geom=np.array([np.log(max(w,h)*gsd/20),np.log(min(w,h)*gsd/20),area/(w*h),np.log(side*gsd/50)],np.float32)
    return patch.transpose(2,0,1).copy(),mask[None],geom,center.astype(np.float32)

def blend_regions(probs, labels, table, alpha=.3, weights=(1,1,1), mode='log', confidence_power=0.):
    """Retain the pixel network's building probability while changing damage class."""
    if not len(table):return probs
    if table.shape[1]==5:
        return blend_proposal_regions(probs,labels,table,alpha,weights,mode)
    lookup=np.ones((int(labels.max())+1,3),np.float32)/3
    active=np.zeros(len(lookup),np.float32)
    ids=table[:,0].astype(np.int64);p=table[:,1:4].astype(np.float32)*np.asarray(weights,np.float32)[None]
    p/=p.sum(1,keepdims=True).clip(1e-6);lookup[ids]=p;active[ids]=alpha
    if confidence_power:
        confidence=(1+(p*np.log(p.clip(1e-7))).sum(1)/np.log(3)).clip(0,1)
        active[ids]*=confidence**confidence_power
    out=probs.copy();foreground=out[1:].sum(0,keepdims=True)
    q=out[1:]/foreground.clip(1e-6);r=lookup[labels].transpose(2,0,1);a=active[labels][None]
    if mode=='log':
        q=np.exp((1-a)*np.log(q.clip(1e-5))+a*np.log(r.clip(1e-5)))
        q/=q.sum(0,keepdims=True).clip(1e-6)
    else:q=q*(1-a)+r*a
    out[1:]=q*foreground
    return out

def blend_proposal_regions(probs,labels,table,alpha=.3,weights=(1,1,1,1),mode='log'):
    """Blend a trained four-class region posterior, including false detections."""
    if len(weights)!=4:raise ValueError('Four-class region models need four class weights')
    if mode=='damage_only':
        damage=np.column_stack([table[:,0],table[:,2:5]])
        return blend_regions(probs,labels,damage,alpha,weights[1:],mode='log')
    lookup=np.ones((int(labels.max())+1,4),np.float32)/4
    active=np.zeros(len(lookup),np.float32)
    ids=table[:,0].astype(np.int64);posterior=table[:,1:5].astype(np.float32)*np.asarray(weights,np.float32)[None]
    posterior/=posterior.sum(1,keepdims=True).clip(1e-7)
    lookup[ids]=posterior;active[ids]=alpha
    regional=lookup[labels].transpose(2,0,1);a=active[labels][None]
    if mode=='suppress':
        # A regional purity estimate can reject false detections. It must not
        # expand uncertain pixel boundaries merely because the region is a roof.
        foreground=probs[1:].sum(0,keepdims=True)
        region_fg=1-regional[:1]
        odds=(1-a)*(np.log(foreground.clip(1e-7))-np.log((1-foreground).clip(1e-7)))
        odds+=a*(np.log(region_fg.clip(1e-7))-np.log((1-region_fg).clip(1e-7)))
        refined=np.minimum(foreground,1/(1+np.exp(-odds.clip(-50,50))))
        q=np.concatenate([1-refined,probs[1:]*(refined/foreground.clip(1e-7))],axis=0)
        return np.where(a>0,q,probs)
    if mode=='log':
        q=np.exp((1-a)*np.log(probs.clip(1e-7))+a*np.log(regional.clip(1e-7)))
        q/=q.sum(0,keepdims=True).clip(1e-7)
    else:q=(1-a)*probs+a*regional
    return np.where(a>0,q,probs)

class RegionRefiner:
    def __init__(self,spec,device):
        self.spec=spec;self.device=device;self.stats=json.load(open('geo_stats.json'))
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False,mmap=True)
        self.model=RegionClassifier(**ck['config'],pretrained=False)
        self.model.load_state_dict(ck['model']);self.model.to(device).eval()
        self.extra_refiners=[RegionRefiner(member,device) for member in spec.get('extra_models',[])]

    @torch.inference_mode()
    def classify(self,x,event,probs,event_name):
        image=x[0,:4].permute(1,2,0).float().cpu().numpy()
        coordinates=x[0,4:6].permute(1,2,0).float().cpu().numpy()
        binary=(probs[1:].sum(0)>=self.spec.get('threshold',.5)).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
        ids=np.flatnonzero((stats[:,4]>=self.spec.get('min_area',24))&(stats[:,4]<=self.spec.get('max_area',150000)))
        ids=ids[ids!=0];tables=[];batch=self.spec.get('batch',32)
        mean=self.stats[event_name]['mean']
        for start in range(0,len(ids),batch):
            sub=ids[start:start+batch]
            data=[component_inputs(image,coordinates,labels,stats,c,mean,self.spec.get('size',256)) for c in sub]
            xx,mm,gg,cc=[torch.from_numpy(np.stack(z)).to(self.device) for z in zip(*data)]
            pp=0;tta=self.spec.get('tta',1)
            for t in range(tta):
                inp=xx.flip(-1) if t%2 else xx;mask=mm.flip(-1) if t%2 else mm
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=self.model(inp,mask,event.expand(len(sub)),gg,cc)
                pp=pp+(logits.float()/self.spec.get('temperature',1.)).softmax(1)/tta
            tables.append(np.concatenate([sub[:,None],pp.cpu().numpy()],1))
        table=np.concatenate(tables) if tables else np.empty((0,1+self.model.config.get('num_classes',3)),np.float32)
        return labels,table

    def __call__(self,x,event,probs,event_name):
        p=probs[0].float().cpu().numpy();labels,table=self.classify(x,event,p,event_name)
        classes=self.model.config.get('num_classes',3)
        p=blend_regions(p,labels,table,self.spec.get('alpha',.3),self.spec.get('class_weights',[1.]*classes),self.spec.get('mode','log'),self.spec.get('confidence_power',0.))
        result=torch.from_numpy(p).to(self.device)[None]
        if self.extra_refiners:
            weight=self.spec.get('ensemble_weight',1.)
            result=result*weight;total=weight
            for member in self.extra_refiners:
                weight=member.spec.get('ensemble_weight',1.)
                if weight:
                    result=result+member(x,event,probs,event_name)*weight
                    total+=weight
            if total<=0:raise ValueError('Region ensemble weights must have a positive sum')
            result=result/total
        return result
