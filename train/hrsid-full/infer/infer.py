"""Inference: trained detectors, mask refiners, and optional ensembling."""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from torchvision.ops import nms
from pycocotools import mask as mask_utils
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from d2_model import load_config
from refiner import build_refiner, crop_geometry, crop_patch, make_input,make_mask_hint
from mask_post import clean_mask
from pixel_refiner import PixelRefiner,pixel_input


def encode(mask):
    r=mask_utils.encode(np.asfortranarray(mask,dtype=np.uint8))
    return {'size':[int(v) for v in r['size']],'counts':r['counts'].decode('ascii')}


def detector_masks(instances):
    if instances.has('pred_masks'):
        return instances.pred_masks[:,0].float().cpu().numpy()
    return np.zeros((len(instances),1,1),np.float32)


def paste_local(prob,box,shape):
    h,w=shape
    sx=(box[2]-box[0])/prob.shape[1];sy=(box[3]-box[1])/prob.shape[0]
    mat=np.array([[sx,0,box[0]+.5*sx-.5],[0,sy,box[1]+.5*sy-.5]],np.float32)
    return cv2.warpAffine(prob.astype(np.float32),mat,(w,h),flags=cv2.INTER_LINEAR,borderValue=0)


def undo_view(boxes,masks,k,flip,h,w):
    if flip:
        vw=h if k%2 else w
        boxes=boxes[:,[2,1,0,3]]*np.array([-1,1,-1,1])+np.array([vw,0,vw,0])
        masks=masks[:,:,::-1]
    b=boxes.copy()
    if k==1:
        boxes=np.stack([w-b[:,3],b[:,0],w-b[:,1],b[:,2]],axis=1)
    elif k==2:
        boxes=np.stack([w-b[:,2],h-b[:,3],w-b[:,0],h-b[:,1]],axis=1)
    elif k==3:
        boxes=np.stack([b[:,1],h-b[:,2],b[:,3],h-b[:,0]],axis=1)
    masks=np.rot90(masks,-k,axes=(1,2))
    return boxes,masks


def box_iou(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(1)
    return inter/(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[:,2:]-b[:,:2],0).prod(1)-inter+1e-6)


def coarse_mask_iou(box_a,mask_a,box_b,mask_b):
    x0,y0=np.floor(np.minimum(box_a[:2],box_b[:2])).astype(int)-1
    x1,y1=np.ceil(np.maximum(box_a[2:],box_b[2:])).astype(int)+1
    if x1<=x0 or y1<=y0:return 0.
    origin=np.array([x0,y0,x0,y0]);shape=(y1-y0,x1-x0)
    a=paste_local(mask_a,box_a-origin,shape)>.5;b=paste_local(mask_b,box_b-origin,shape)>.5
    return float((a&b).sum()/max(1,(a|b).sum()))


def fuse_detections(views,threshold=.55,mask_threshold=None,exclusive=False,box_weights=None):
    total_weight=sum(v[3] for v in views)
    candidates=[]
    for view,(boxes,scores,masks,weight) in enumerate(views):
        candidates.extend((float(score),box,mask,weight,view) for score,box,mask in zip(scores,boxes,masks))
    candidates.sort(key=lambda v:-v[0])
    groups=[];group_boxes=[]
    for score,box,mask,weight,view in candidates:
        location_weight=score*weight*(max(box_weights[view],1e-4) if box_weights is not None else 1.)
        ious=box_iou(box,np.array(group_boxes)) if groups else np.zeros(0)
        if exclusive:
            for j,g in enumerate(groups):
                if any(item[4]==view for item in g['items']):ious[j]=0.
        if mask_threshold is not None:
            for j in np.where(ious>threshold)[0]:
                representative=groups[j]['items'][0]
                if coarse_mask_iou(box,mask,representative[1],representative[2])<mask_threshold:ious[j]=0.
        idx=int(ious.argmax()) if len(ious) else -1
        if idx>=0 and ious[idx]>threshold:
            g=groups[idx]
            g['items'].append((score,box,mask,weight,view))
            g['sum']+=box*location_weight;g['weight']+=location_weight
            group_boxes[idx]=g['sum']/g['weight']
        else:
            groups.append({'items':[(score,box,mask,weight,view)],'sum':box*location_weight,'weight':location_weight})
            group_boxes.append(box.copy())
    fused=[]
    for box,g in zip(group_boxes,groups):
        # Average evidence over views, with at most one score per view.
        support={}
        for score,_,_,weight,view in g['items']:
            support[view]=max(support.get(view,0),score*weight)
        score=sum(support.values())/max(total_weight,1e-6)
        fused.append({'box':box,'score':float(score),'items':g['items']})
    return sorted(fused,key=lambda x:-x['score'])[:180]


class Pipeline:
    def __init__(self, settings):
        self.settings=settings
        if settings.get('skip_detector_masks'):
            assert settings.get('refiners') and settings.get('refiner_mix',1.)==1.
            assert not any(spec.get('hints') for spec in settings['refiners'])
            assert settings.get('fusion_mask_iou') is None
            assert settings.get('refiner_max_area',1e9)>=1e9
        self.detectors=[]
        for spec in settings['detectors']:
            if spec.get('kind')=='center':
                from center_detector import CenterDetector
                model=CenterDetector().cuda().eval()
                model.load_state_dict(torch.load(spec['weights'],map_location='cpu',weights_only=False)['model'])
            else:
                cfg=load_config(spec['config'])
                cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=spec.get('score_threshold',.01)
                cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST=spec.get('nms_threshold',.5)
                cfg.TEST.DETECTIONS_PER_IMAGE=150
                model=build_model(cfg).eval()
                DetectionCheckpointer(model).load(spec['weights'])
                if settings.get('skip_detector_masks'):model.roi_heads.mask_on=False
            self.detectors.append((model,spec))
        self.refiners=[]
        for spec in settings.get('refiners',[]):
            model=build_refiner(encoder=spec.get('encoder','resnet34'),detail=spec.get('detail',False),dino=spec.get('dino',False),dino_kind=spec.get('dino_kind','sat'),hints=spec.get('hints',False)).cuda().eval()
            model.load_state_dict(torch.load(spec['weights'],map_location='cpu',weights_only=False)['model'])
            self.refiners.append((model,spec))
        self.pixel_refiner=None
        if settings.get('pixel_refiner'):
            self.pixel_refiner=PixelRefiner().cuda().eval()
            self.pixel_refiner.load_state_dict(torch.load(settings['pixel_refiner']['weights'],map_location='cpu',weights_only=False)['model'])
        self.quality_model=None
        if settings.get('quality_model'):
            from mask_quality import MaskQuality
            spec=settings['quality_model']
            self.quality_model=MaskQuality(encoder=spec.get('encoder','resnet18'),size=spec.get('size',128)).cuda().eval()
            self.quality_model.load_state_dict(torch.load(settings['quality_model']['weights'],map_location='cpu',weights_only=False)['model'])

    @torch.inference_mode()
    def estimate_quality(self,inputs):
        spec=self.settings['quality_model'];scores=[]
        views=spec.get('views',[[k,False] for k in range(4)])
        batch=spec.get('batch',96)
        for begin in range(0,len(inputs),batch):
            x=torch.from_numpy(np.stack([z[0] for z in inputs[begin:begin+batch]])).cuda()
            p=torch.from_numpy(np.stack([z[1] for z in inputs[begin:begin+batch]])).cuda()
            acc=None
            for k,flip in views:
                xi=torch.rot90(x,int(k),(-2,-1));pi=torch.rot90(p,int(k),(-2,-1))
                if flip:xi=xi.flip(-1);pi=pi.flip(-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):q=self.quality_model(xi,pi)
                q=q.float().sigmoid().mean(1);acc=q if acc is None else acc+q
            scores.extend((acc/len(views)).cpu().tolist())
        return scores

    @torch.inference_mode()
    def detect(self,image):
        h,w=image.shape[:2];views=[];box_weights=[]
        for model,spec in self.detectors:
            settings=[(s,int(k),bool(f)) for s in spec.get('sizes',[1024]) for k,f in spec.get('views',[[0,False]])]
            if spec.get('tile_size'):
                for size,k,flip in settings:
                    im=np.rot90(image,k)
                    if flip:im=im[:,::-1]
                    vh,vw=im.shape[:2];tile=int(spec['tile_size']);overlap=int(spec.get('tile_overlap',96))
                    def starts(length):
                        if length<=tile:return [0]
                        return sorted(set(list(range(0,length-tile+1,tile-overlap))+[length-tile]))
                    regions=[(x,y,min(x+tile,vw),min(y+tile,vh)) for y in starts(vh) for x in starts(vw)]
                    boxes=[];scores=[];masks=[]
                    for begin in range(0,len(regions),spec.get('batch',4)):
                        inputs=[];metas=[]
                        for x0,y0,x1,y1 in regions[begin:begin+spec.get('batch',4)]:
                            patch=im[y0:y1,x0:x1];scale=size/min(patch.shape[:2])
                            resized=cv2.resize(patch,(round(patch.shape[1]*scale),round(patch.shape[0]*scale)))
                            inputs.append({'image':torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).cuda()})
                            metas.append((x0,y0,x1,y1,resized.shape[0],resized.shape[1]))
                        with torch.autocast('cuda',dtype=torch.bfloat16):results=model.inference(inputs,do_postprocess=False)
                        for r,(x0,y0,x1,y1,rh,rw) in zip(results,metas):
                            b=r.pred_boxes.tensor.float().cpu().numpy()*np.array([(x1-x0)/rw,(y1-y0)/rh]*2,np.float32)
                            b+=np.array([x0,y0,x0,y0],np.float32)
                            center=(b[:,:2]+b[:,2:])/2
                            keep=np.ones(len(b),bool)
                            # Avoid partial objects at artificial crop boundaries.
                            guard=spec.get('tile_guard',12)
                            if x0>0:keep&=b[:,0]>x0+guard
                            if y0>0:keep&=b[:,1]>y0+guard
                            if x1<vw:keep&=b[:,2]<x1-guard
                            if y1<vh:keep&=b[:,3]<y1-guard
                            boxes.extend(b[keep]);scores.extend(r.scores.float().cpu().numpy()[keep]);masks.extend(detector_masks(r)[keep])
                    if boxes:
                        boxes=np.asarray(boxes);scores=np.asarray(scores);masks=np.asarray(masks)
                        keep=nms(torch.from_numpy(boxes.astype(np.float32)),torch.from_numpy(scores.astype(np.float32)),.5).numpy()
                        boxes,masks=undo_view(boxes[keep],masks[keep],k,flip,h,w)
                        views.append((boxes,scores[keep],masks,spec.get('weight',1.)/len(settings)))
                    else:
                        views.append((np.zeros((0,4)),np.zeros(0),np.zeros((0,56,56)),spec.get('weight',1.)/len(settings)))
                    box_weights.append(spec.get('box_weight',1.))
                continue
            batch_size=spec.get('batch',4)
            for begin in range(0,len(settings),batch_size):
                metas=[];inputs=[]
                for size,k,flip in settings[begin:begin+batch_size]:
                    im=np.rot90(image,k)
                    if flip:im=im[:,::-1]
                    vh,vw=im.shape[:2];scale=size/min(vh,vw)
                    im=cv2.resize(im,(round(vw*scale),round(vh*scale)),interpolation=cv2.INTER_LINEAR)
                    inputs.append({'image':torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1))).cuda()})
                    metas.append((k,flip,vh,vw,im.shape[0],im.shape[1]))
                with torch.autocast('cuda',dtype=torch.bfloat16):results=model.inference(inputs,do_postprocess=False)
                for r,(k,flip,vh,vw,rh,rw) in zip(results,metas):
                    boxes=r.pred_boxes.tensor.float().cpu().numpy()*np.array([vw/rw,vh/rh,vw/rw,vh/rh],np.float32)
                    scores=r.scores.float().cpu().numpy()**spec.get('score_power',1.);masks=detector_masks(r)
                    boxes,masks=undo_view(boxes,masks,k,flip,h,w)
                    views.append((boxes,scores,masks,spec.get('weight',1.)/len(settings)))
                    box_weights.append(spec.get('box_weight',1.))
        return fuse_detections(views,self.settings.get('fusion_iou',.55),self.settings.get('fusion_mask_iou'),self.settings.get('exclusive_views',False),box_weights)

    @torch.inference_mode()
    def refine(self,gray,groups):
        all_predictions=[]
        for model,spec in self.refiners:
            inputs=[];crops=[]
            for g in groups:
                crop=crop_geometry(g['box'],margin=spec.get('margin',1.65),min_side=spec.get('min_side',24.))
                size=spec.get('size',192)
                if spec.get('pixels_per_pixel'):
                    size=min(spec.get('max_size',512),max(size,int(np.ceil((crop[2]-crop[0])*spec['pixels_per_pixel']/32))*32))
                im,prompt,_,crop=crop_patch(gray,g['box'],crop=crop,size=size)
                inp=make_input(im,prompt)
                if spec.get('hints'):
                    hint=make_mask_hint(g['items'],crop,size,shift=spec.get('hint_shift',.5));inp=np.concatenate([inp,hint[None]],0)
                inputs.append(inp);crops.append(crop)
            if not inputs:
                all_predictions.append(([],[],[],spec));continue
            views=spec.get('views',[[0,False]])
            gammas=spec.get('gammas',[1.])
            sums=[None]*len(inputs);quality=[0.]*len(inputs);by_size={}
            for i,inp in enumerate(inputs):by_size.setdefault(inp.shape[-1],[]).append(i)
            batches=[]
            for size,indices in by_size.items():
                batch_size=max(1,int(spec.get('batch',96)*min(1.,(spec.get('size',192)/size)**2)))
                batches.extend(indices[begin:begin+batch_size] for begin in range(0,len(indices),batch_size))
            for indices in batches:
                x=torch.from_numpy(np.stack([inputs[i] for i in indices])).cuda()
                acc=None;qs=None
                for gamma in gammas:
                    gx=x
                    if gamma!=1.:
                        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
                        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
                        gx=x.clone();gx[:,:3]=((x[:,:3]*std+mean).clamp(0,1).pow(gamma)-mean)/std
                    for k,flip in views:
                        v=torch.rot90(gx,int(k),dims=(-2,-1))
                        if flip:v=v.flip(-1)
                        with torch.autocast('cuda',dtype=torch.bfloat16):p,q=model(v)
                        p=p[:,0].float().sigmoid()
                        if flip:p=p.flip(-1)
                        p=torch.rot90(p,-int(k),dims=(-2,-1))
                        acc=p if acc is None else acc+p
                        q=q.float().sigmoid().flatten();qs=q if qs is None else qs+q
                count=len(views)*len(gammas)
                predictions=(acc/count).cpu().numpy();qualities=(qs/count).cpu().tolist()
                for j,index in enumerate(indices):sums[index]=predictions[j];quality[index]=qualities[j]
            all_predictions.append((sums,crops,quality,spec))
        return all_predictions

    @torch.inference_mode()
    def correct_native_pixels(self,gray,groups,ref):
        spec=self.settings['pixel_refiner'];window=int(spec['window']);shape=(window,window)
        h,w=gray.shape;origins=[];inputs=[];coarse=[]
        det_shift=np.array(self.settings.get('detector_shift',[0.,0.])*2)
        default_mix=self.settings.get('refiner_mix',1. if self.refiners else 0.)
        for i,g in enumerate(groups):
            a,b=np.round((g['box'][:2]+g['box'][2:])/2-window/2).astype(int)
            origins.append((a,b));origin=np.array([a,b,a,b]);prob=np.zeros(shape,np.float32)
            mix=default_mix
            if np.prod(g['box'][2:]-g['box'][:2])>self.settings.get('refiner_max_area',1e9):mix=0.
            if mix<1:
                denom=sum(v[0]*v[3] for v in g['items'])
                for score,box,mask,weight,view in g['items']:
                    prob+=paste_local(mask,box+det_shift-origin,shape)*(score*weight/max(denom,1e-8))*(1-mix)
            if ref:
                denom=sum(r.get('mask_weight',r.get('weight',1.)) for *_,r in ref)
                for masks,crops,qualities,r in ref:
                    weight=r.get('mask_weight',r.get('weight',1.))/max(denom,1e-8)
                    shift=np.array(r.get('shift',[-.5,-.5])*2)
                    prob+=paste_local(masks[i],crops[i]+shift-origin,shape)*weight*mix
            xs=a+np.arange(window);ys=b+np.arange(window)
            prob*=((xs>=0)&(xs<w))[None]&((ys>=0)&(ys<h))[:,None]
            coarse.append(prob);inputs.append(pixel_input(gray,g['box'],(a,b),shape,raw=spec.get('raw_input',False)))
        corrected=[];batch=int(spec.get('batch',64));views=spec.get('views',[[k,False] for k in range(4)])
        for begin in range(0,len(inputs),batch):
            x=torch.from_numpy(np.stack(inputs[begin:begin+batch])).cuda()
            p=torch.from_numpy(np.stack(coarse[begin:begin+batch])[:,None]).cuda();acc=None
            for k,flip in views:
                xi=torch.rot90(x,int(k),(-2,-1));pi=torch.rot90(p,int(k),(-2,-1))
                if flip:xi=xi.flip(-1);pi=pi.flip(-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):z=self.pixel_refiner(xi,pi)
                z=z.float().sigmoid()
                if flip:z=z.flip(-1)
                z=torch.rot90(z,-int(k),(-2,-1));acc=z if acc is None else acc+z
            corrected.extend((acc/len(views))[:,0].cpu().numpy())
        return [(a,b,p) for (a,b),p in zip(origins,corrected)]

    @torch.inference_mode()
    def __call__(self,image,cache_file=None,detection_file=None):
        h,w=image.shape[:2]
        if detection_file is not None and detection_file.exists():
            groups=torch.load(detection_file,map_location='cpu',weights_only=False)
        else:
            groups=self.detect(image)
            if detection_file is not None:torch.save(groups,detection_file)
        # Mask refinement is independent for each proposal. Discard the same
        # scores that would be skipped below before paying for their masks.
        groups=[g for g in groups if g['score']>=self.settings.get('min_score',.001)]
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        ref=self.refine(gray,groups)
        pixel_outputs=None
        if self.pixel_refiner is not None and self.settings['pixel_refiner'].get('window'):
            pixel_outputs=self.correct_native_pixels(gray,groups,ref)
        instances=[];cached={};cache_boxes=[];cache_scores=[];cache_quality=[];proposal_boxes=[]
        quality_inputs=[];quality_cache_indices=[]
        mix=self.settings.get('refiner_mix',1. if self.refiners else 0.)
        det_shift=np.array(self.settings.get('detector_shift',[0.,0.])*2)
        for i,g in enumerate(groups):
            if g['score']<self.settings.get('min_score',.001):continue
            extents=[v[1]+det_shift for v in g['items']]
            for _,crops,_,spec in ref:
                shift=np.array(spec.get('shift',[-.5,-.5])*2)
                extents.append(crops[i]+shift)
            if pixel_outputs is not None:
                a,b,pixel_prob=pixel_outputs[i]
                extents.append(np.array([a,b,a+pixel_prob.shape[1],b+pixel_prob.shape[0]]))
            extents=np.asarray(extents)
            x0=max(0,int(np.floor(extents[:,0].min()))-1);y0=max(0,int(np.floor(extents[:,1].min()))-1)
            x1=min(w,int(np.ceil(extents[:,2].max()))+1);y1=min(h,int(np.ceil(extents[:,3].max()))+1)
            if x1<=x0 or y1<=y0:continue
            origin=np.array([x0,y0,x0,y0]);shape=(y1-y0,x1-x0)
            actual_mix=mix
            if (g['box'][2]-g['box'][0])*(g['box'][3]-g['box'][1])>self.settings.get('refiner_max_area',1e9):actual_mix=0.
            prob=np.zeros(shape,np.float32)
            if actual_mix<1:
                denom=sum(v[0]*v[3] for v in g['items'])
                for score,box,mask,weight,view in g['items']:
                    prob+=paste_local(mask,box+det_shift-origin,shape)*(score*weight/max(denom,1e-8))*(1-actual_mix)
            quality=1.
            if ref:
                denom=sum(spec.get('mask_weight',spec.get('weight',1.)) for *_,spec in ref)
                qdenom=sum(spec.get('quality_weight',spec.get('weight',1.)) for *_,spec in ref)
                quality=0.
                for masks,crops,qualities,spec in ref:
                    weight=spec.get('mask_weight',spec.get('weight',1.))/max(denom,1e-8)
                    qweight=spec.get('quality_weight',spec.get('weight',1.))/max(qdenom,1e-8)
                    shift=np.array(spec.get('shift',[-.5,-.5])*2)
                    prob+=paste_local(masks[i],crops[i]+shift-origin,shape)*weight*actual_mix
                    quality+=qualities[i]*qweight
            original_alternative_prob=(prob.copy() if self.pixel_refiner is not None
                and self.settings['pixel_refiner'].get('original_alternatives') else None)
            base_certainty=None
            if self.pixel_refiner is not None and self.settings['pixel_refiner'].get('keep_base_certainty'):
                base_mask=clean_mask(prob>self.settings.get('mask_threshold',.5),self.settings.get('largest_component',False),self.settings.get('fill_holes',False)).astype(bool)
                base_certainty=float(prob[base_mask].sum()/max(float(base_mask.sum()+prob[~base_mask].sum()),1e-6))
            if pixel_outputs is not None:
                a,b,corrected=pixel_outputs[i];ph,pw=corrected.shape
                l=max(x0,a);r=min(x1,a+pw);t=max(y0,b);bt=min(y1,b+ph)
                if r>l and bt>t:
                    mix_pixel=self.settings['pixel_refiner'].get('mix',1.)
                    prob[t-y0:bt-y0,l-x0:r-x0]*=1-mix_pixel
                    prob[t-y0:bt-y0,l-x0:r-x0]+=corrected[t-b:bt-b,l-a:r-a]*mix_pixel
            elif self.pixel_refiner is not None:
                spec=self.settings['pixel_refiner'];inp=torch.from_numpy(pixel_input(gray,g['box'],(x0,y0),shape)[None]).cuda()
                coarse=torch.from_numpy(prob[None,None]).cuda();acc=None
                views=spec.get('views',[[0,False]])
                for k,flip in views:
                    xi=torch.rot90(inp,int(k),(-2,-1));pi=torch.rot90(coarse,int(k),(-2,-1))
                    if flip:xi=xi.flip(-1);pi=pi.flip(-1)
                    with torch.autocast('cuda',dtype=torch.bfloat16):z=self.pixel_refiner(xi,pi)
                    z=z.float().sigmoid()
                    if flip:z=z.flip(-1)
                    z=torch.rot90(z,-int(k),(-2,-1));acc=z if acc is None else acc+z
                corrected=(acc/len(views))[0,0].cpu().numpy()
                mix_pixel=spec.get('mix',1.);prob=prob*(1-mix_pixel)+corrected*mix_pixel
            base_power=(self.settings.get('quality_power',0.) if self.quality_model is None
                        else self.settings['quality_model'].get('base_power',0.))
            score=g['score']*quality**base_power
            if cache_file is not None:
                cached['mask_'+str(len(cache_boxes))]=prob.astype(np.float16)
                cache_boxes.append([x0,y0,x1,y1]);cache_scores.append(g['score']);cache_quality.append(quality);proposal_boxes.append(g['box'])
            mask=prob>self.settings.get('mask_threshold',.5)
            mask=clean_mask(mask,self.settings.get('largest_component',False),self.settings.get('fill_holes',False))
            if not mask.any():continue
            if self.settings.get('certainty_power',0):
                selected=mask.astype(bool)
                certainty=(base_certainty if base_certainty is not None else float(prob[selected].sum()/max(float(mask.sum()+prob[~selected].sum()),1e-6)))
                score*=certainty**self.settings['certainty_power']
            full=np.zeros((h,w),np.uint8);full[y0:y1,x0:x1]=mask
            inst={'score':min(1.,max(0.,float(score))),'rle':encode(full)}
            alternative_spec=self.settings.get('mask_alternatives',{})
            if alternative_spec and score>=alternative_spec.get('min_score',.05):
                alternatives=[]
                for threshold in alternative_spec.get('thresholds',[.35,.75]):
                    alternative=(original_alternative_prob if original_alternative_prob is not None else prob)>threshold
                    if not alternative.any():continue
                    full_alternative=np.zeros((h,w),np.uint8);full_alternative[y0:y1,x0:x1]=alternative
                    rle=encode(full_alternative)
                    if rle['counts']!=inst['rle']['counts']:
                        alternatives.append({'score':inst['score']*alternative_spec.get('score_scale',.1),'rle':rle})
                inst['alternatives']=alternatives
            instances.append(inst)
            if self.quality_model is not None:
                from mask_quality import quality_input
                quality_inputs.append(quality_input(gray,g['box'],prob,(x0,y0)))
                if cache_file is not None:quality_cache_indices.append(len(cache_quality)-1)
        if self.quality_model is not None and quality_inputs:
            qualities=self.estimate_quality(quality_inputs)
            power=self.settings['quality_model'].get('power',self.settings.get('quality_power',.5))
            minimum=self.settings.get('mask_alternatives',{}).get('min_score',.05)
            for i,(inst,quality) in enumerate(zip(instances,qualities)):
                factor=quality**power;inst['score']*=factor
                if inst['score']<minimum:inst.pop('alternatives',None)
                for alternative in inst.get('alternatives',[]):alternative['score']*=factor
                if cache_file is not None:cache_quality[quality_cache_indices[i]]=quality
        if cache_file is not None:
            np.savez_compressed(cache_file,**cached,boxes=np.array(cache_boxes),proposal_boxes=np.array(proposal_boxes),scores=np.array(cache_scores),quality=np.array(cache_quality),shape=np.array([h,w]))
        instances.sort(key=lambda x:-x['score'])
        kept=[]
        for inst in instances:
            if kept and np.max(mask_utils.iou([inst['rle']],[x['rle'] for x in kept],[0]*len(kept)))>self.settings.get('mask_nms',.6):continue
            kept.append(inst)
            if len(kept)>=100:break
        result=[{'score':x['score'],'rle':x['rle']} for x in kept]
        for inst in kept:result.extend(inst.get('alternatives',[]))
        result.sort(key=lambda x:-x['score'])
        return {'instances':result[:100]}


@torch.inference_mode()
def worker(rank,world,args,paths,settings):
    torch.set_num_threads(4);cv2.setNumThreads(0);torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    pipeline=Pipeline(settings)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    cache=Path(args.cache) if args.cache else None
    if cache:cache.mkdir(parents=True,exist_ok=True)
    detection_cache=Path(args.detection_cache) if args.detection_cache else None
    if detection_cache:detection_cache.mkdir(parents=True,exist_ok=True)
    paths=paths[rank::world];start=time.time()
    for i,path in enumerate(paths):
        im=cv2.imread(str(path))
        if im is None:raise RuntimeError(f'Cannot read {path}')
        pred=pipeline(im[:,:,::-1],cache/(path.stem+'.npz') if cache else None,detection_cache/(path.stem+'.pth') if detection_cache else None)
        file=out/(path.stem+'.json');tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(pred));os.replace(tmp,file)
        if (i+1)%20==0 or i+1==len(paths):print(f'GPU {rank}: {i+1}/{len(paths)}, {time.time()-start:.1f}s',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--settings',default='inference.json');p.add_argument('--annotations',default='');p.add_argument('--gpus',type=int,default=4)
    p.add_argument('--cache',default='');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--detection-cache',default='')
    args=p.parse_args();settings=json.load(open(args.settings))
    if args.annotations:paths=[Path(args.input)/im['file_name'] for im in json.load(open(args.annotations))['images']]
    else:paths=sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.tif','.tiff'))
    if args.limit:paths=paths[:args.limit]
    world=min(args.gpus,torch.cuda.device_count())
    if world==1:worker(0,world,args,paths,settings)
    else:mp.spawn(worker,args=(world,args,paths,settings),nprocs=world,join=True)


if __name__=='__main__':main()
