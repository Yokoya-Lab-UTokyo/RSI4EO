"""Neural instance predictions with optional augmentation, pixel fusion and ROI refinement."""
import argparse,time,json,math
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from det_model import build_detector as build_base_detector
def build_detector(pretrained,size,arch):
    if arch in ('dino','dino_ft','dino_full','dino2_ft','dino2_full'):
        from det_dino import build_dino_detector
        return build_dino_detector(pretrained,size,'full' if arch.endswith('_full') else arch.endswith('_ft'),2 if arch.startswith('dino2') else 3)
    return build_base_detector(pretrained,size,arch)
from dino_model import build_seg
from refine_model import Refiner
from inference_utils import encode,write_predictions
from predict_seg import transform,untransform

def iou_boxes(box,boxes):
    tl=np.maximum(box[:2],boxes[:,:2]);br=np.minimum(box[2:],boxes[:,2:]);inter=np.maximum(br-tl,0).prod(1)
    return inter/np.maximum((box[2]-box[0])*(box[3]-box[1])+(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])-inter,1)

def reverse_box(box,k,h,w):
    x0,y0,x1,y1=box
    if k%4==1:box=np.array([w-y1,x0,w-y0,x1])
    elif k%4==2:box=np.array([w-x1,h-y1,w-x0,h-y0])
    elif k%4==3:box=np.array([y0,h-x1,y1,h-x0])
    if k>=4:box=np.array([w-box[2],box[1],w-box[0],box[3]])
    return box

def make_proposal(box,score,prob):
    h,w=prob.shape;x0=max(0,int(math.floor(box[0]))-2);y0=max(0,int(math.floor(box[1]))-2);x1=min(w,int(math.ceil(box[2]))+2);y1=min(h,int(math.ceil(box[3]))+2)
    if x1<=x0 or y1<=y0:return None
    crop=prob[y0:y1,x0:x1]
    return {'box':np.asarray(box,dtype=np.float32),'score':float(score),'roi':(x0,y0,x1,y1),'prob':crop.copy(),'n':1}

def fuse_proposals(props,shape,total=1,mask_match=False,support_weight=.3,box_iou=.5):
    if not props:return []
    props=sorted(props,key=lambda p:p['score'],reverse=True);out=[]
    while props and len(out)<150:
        anchor=props[0];boxes=np.stack([p['box'] for p in props]);ious=iou_boxes(anchor['box'],boxes)
        if mask_match:
            matched=[];ax0,ay0,ax1,ay1=anchor['roi'];am=anchor['prob']>127;aa=am.sum()
            for j in np.where(ious>.2)[0]:
                other=props[j];bx0,by0,bx1,by1=other['roi'];bm=other['prob']>127;ba=bm.sum()
                if aa<5 or ba<5:
                    if ious[j]>.65:matched.append(j)
                    continue
                xx0=max(ax0,bx0);yy0=max(ay0,by0);xx1=min(ax1,bx1);yy1=min(ay1,by1)
                inter=0 if xx1<=xx0 or yy1<=yy0 else np.logical_and(am[yy0-ay0:yy1-ay0,xx0-ax0:xx1-ax0],bm[yy0-by0:yy1-by0,xx0-bx0:xx1-bx0]).sum()
                miou=inter/max(1,aa+ba-inter)
                if miou>.4 or (ious[j]>.8 and miou>.15):matched.append(j)
            inds=np.asarray(matched,dtype=int)
        else:inds=np.where(ious>box_iou)[0]
        inds=inds if len(inds) else np.array([0]);group=[props[i] for i in inds];selected=set(inds.tolist());props=[p for i,p in enumerate(props) if i not in selected]
        weights=np.array([g['score'] for g in group]);box=np.average(np.stack([g['box'] for g in group]),axis=0,weights=weights)
        x0=min(g['roi'][0] for g in group);y0=min(g['roi'][1] for g in group);x1=max(g['roi'][2] for g in group);y1=max(g['roi'][3] for g in group)
        prob=np.zeros((y1-y0,x1-x0),np.float32)
        for weight,g in zip(weights,group):
            gx0,gy0,gx1,gy1=g['roi'];prob[gy0-y0:gy1-y0,gx0-x0:gx1-x0]+=g['prob'].astype(np.float32)/255*weight
        prob/=weights.sum()
        # A small support adjustment keeps unique predictions while rewarding stable detections.
        score=float(weights.mean()*(1-support_weight+support_weight*min(len(group)/total,1)))
        out.append({'box':box,'score':score,'roi':(x0,y0,x1,y1),'prob':prob,'n':len(group)})
    return out

@torch.inference_mode()
def refine_proposals(model,image,props,tta=2,size=192,context=2.1,align=False):
    h,w=image.shape[:2];inputs=[];mats=[];bounds=[]
    gray=image[:,:,0].astype(np.float32)/255
    for p in props:
        x0,y0,x1,y1=p['box'];bw=max(3,x1-x0);bh=max(3,y1-y0);cx=(x0+x1)/2;cy=(y0+y1)/2;side=max(16,max(bw,bh)*context);scale=size/side
        angle=0.
        if align:
            py,px=np.where(p['prob']>(127 if p['prob'].dtype==np.uint8 else .5))
            if len(px)>=8:
                points=np.stack([px+p['roi'][0],py+p['roi'][1]],1).astype(np.float32)
                centered=points-points.mean(0);eig,vec=np.linalg.eigh(centered.T@centered/max(1,len(points)))
                if eig[1]>eig[0]*2.5:
                    angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]));rotation=cv2.getRotationMatrix2D((cx,cy),float(angle),1.)
                    pts=points@rotation[:,:2].T+rotation[:,2];lo=pts.min(0);hi=pts.max(0)+1
                    bw=max(3,float(hi[0]-lo[0])*1.1);bh=max(3,float(hi[1]-lo[1])*1.1)
                    center=(lo+hi)/2;inverse=cv2.invertAffineTransform(rotation);cx,cy=(center@inverse[:,:2].T+inverse[:,2]).tolist()
                    side=max(16,max(bw,bh)*context);scale=size/side
        mat=cv2.getRotationMatrix2D((cx,cy),float(angle),float(scale)).astype(np.float32);mat[:,2]+=np.array([size/2-cx,size/2-cy])
        crop=cv2.warpAffine(gray,mat,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        prompt=np.zeros((size,size),np.float32);px=int(size/2-bw*scale/2);py=int(size/2-bh*scale/2);qx=int(size/2+bw*scale/2);qy=int(size/2+bh*scale/2);prompt[max(0,py):min(size,qy),max(0,px):min(size,qx)]=1
        from refine_model import contrast_channel
        inputs.append(np.stack([crop,contrast_channel(crop) if getattr(model,'contrast',False) else crop,prompt]));mats.append(mat)
    if not inputs:return props
    for start in range(0,len(inputs),32):
        batch=torch.from_numpy(np.stack(inputs[start:start+32])).cuda();preds=[];qualities=[]
        for k in range(tta):
            with torch.autocast('cuda',dtype=torch.bfloat16):logits,quality=model(transform(batch,k))
            preds.append(untransform(logits.float().sigmoid(),k));qualities.append(quality.float().sigmoid())
        pred=torch.stack(preds).mean(0)[:,0].cpu().numpy();quality=torch.stack(qualities).mean(0)[:,0].cpu().numpy()
        for j,(prob,q) in enumerate(zip(pred,quality),start):
            # Keep the instance corresponding to the proposal center if spurious islands occur.
            box=props[j]['box'];x0=max(0,int(box[0])-int(max(box[2]-box[0],box[3]-box[1])*.4)-3);y0=max(0,int(box[1])-int(max(box[2]-box[0],box[3]-box[1])*.4)-3);x1=min(w,int(box[2])+int(max(box[2]-box[0],box[3]-box[1])*.4)+3);y1=min(h,int(box[3])+int(max(box[2]-box[0],box[3]-box[1])*.4)+3)
            local_mat=mats[j].astype(np.float64).copy();local_mat[:,2]+=local_mat[:,:2]@np.array([x0,y0])
            pp=cv2.warpAffine(prob,local_mat,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            props[j]['refined_roi']=(x0,y0,x1,y1);props[j]['refined_prob']=pp;props[j]['quality']=float(q)
    return props

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--weights',nargs='+',default=['weights/det_r50.pt']);ap.add_argument('--sizes',nargs='+',type=int,default=[800,1200]);ap.add_argument('--tta',type=int,default=2);ap.add_argument('--seg-weights',nargs='*');ap.add_argument('--seg-scales',nargs='+',type=float,default=[1]);ap.add_argument('--seg-tta',type=int,default=2);ap.add_argument('--seg-blend',type=float,default=.5);ap.add_argument('--add-seg',type=float,default=0.);ap.add_argument('--refiner');ap.add_argument('--refine-tta',type=int,default=2);ap.add_argument('--refine-blend',type=float,default=1.);ap.add_argument('--quality-weight',type=float,default=0.);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--score',type=float,default=.02);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--save-proposals');ap.add_argument('--cfar',type=float,default=0.);ap.add_argument('--center-weights');ap.add_argument('--center-weight',type=float,default=.8);ap.add_argument('--refiners',nargs='*');ap.add_argument('--batch-tta',action='store_true');ap.add_argument('--refine-size',type=int,default=192);ap.add_argument('--box-nms',type=float,default=.4);ap.add_argument('--mask-match',action='store_true');ap.add_argument('--tile-size',type=int,default=0);ap.add_argument('--tile-input',type=int,default=1024);ap.add_argument('--refine-contexts',nargs='+',type=float,default=[2.1]);ap.add_argument('--refiner-vote-quality',action='store_true');ap.add_argument('--boundary');ap.add_argument('--boundary-strength',type=float,default=.5);ap.add_argument('--refine-align',action='store_true');ap.add_argument('--mask-quality');ap.add_argument('--mask-quality-weight',type=float,default=.5);ap.add_argument('--stability-weight',type=float,default=0.);ap.add_argument('--support-weight',type=float,default=.3);ap.add_argument('--save-soft');ap.add_argument('--fill-holes',action='store_true');ap.add_argument('--coarse-size',type=int,default=0);ap.add_argument('--coarse-min-side',type=float,default=96.);ap.add_argument('--center-scales',nargs='+',type=float,default=[1.,1.5]);ap.add_argument('--center-tta',type=int,default=2);ap.add_argument('--center-semantic',action='store_true');ap.add_argument('--missing-mask-fallback',action='store_true');ap.add_argument('--fusion-iou',type=float,default=.5);ap.add_argument('--center-component',action='store_true');ap.add_argument('--save-instance-soft');ap.add_argument('--adaptive-thresholds',nargs='+',type=float,default=None);ap.add_argument('--adaptive-margin',type=float,default=.01);ap.add_argument('--photo-gammas',nargs='+',type=float);ap.add_argument('--photo-size',type=int,default=1200);args=ap.parse_args()
    if args.adaptive_thresholds and not args.mask_quality:raise ValueError('Adaptive threshold selection requires the trained quality model')
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    models=[]
    for weight in args.weights:
        ck=torch.load(weight,map_location='cpu',weights_only=False);model=build_detector(False,args.sizes[0],ck.get('args',{}).get('arch','r50'));model.load_state_dict(ck.get('model',ck),strict=False);model.roi_heads.score_thresh=args.score;model.roi_heads.nms_thresh=args.box_nms;models.append(model.cuda().eval())
    seg_models=[]
    for weight in args.seg_weights or []:
        ck=torch.load(weight,map_location='cpu',weights_only=False);model=build_seg(False,ck.get('args',{}).get('arch','r34'));model.load_state_dict(ck.get('model',ck),strict=False);seg_models.append(model.cuda().eval())
    refiner=None
    if args.refiner:
        ck=torch.load(args.refiner,map_location='cpu',weights_only=False);refiner=Refiner(False,ck.get('args',{}).get('arch','r18'));refiner.load_state_dict(ck['model']);refiner.contrast=ck.get('args',{}).get('contrast',False);refiner.cuda().eval()
    boundary_model=None
    if args.boundary:
        from boundary_refine import load_boundary,correct_boundary
        boundary_model=load_boundary(args.boundary)
    mask_quality_model=None
    if args.mask_quality:
        from quality_model import load_quality,score_masks
        mask_quality_model=load_quality(args.mask_quality)
    extra_refiners=[]
    for weight in args.refiners or []:
        ck=torch.load(weight,map_location='cpu',weights_only=False);net=Refiner(False,ck.get('args',{}).get('arch','r18'));net.load_state_dict(ck['model']);net.contrast=ck.get('args',{}).get('contrast',False);extra_refiners.append(net.cuda().eval())
    center_model=None
    if args.center_weights:
        from center_model import build_center
        from predict_center import center_proposals
        ck=torch.load(args.center_weights,map_location='cpu',weights_only=False);center_model=build_center(False,ck.get('args',{}).get('arch','r34'));center_model.load_state_dict(ck['model']);center_model.cuda().eval()
    paths=sorted(Path(args.input).glob('*.jpg'))[args.shard::args.shards];Path(args.output).mkdir(parents=True,exist_ok=True);start=time.time()
    for i,path in enumerate(paths):
        image=cv2.imread(str(path));h,w=image.shape[:2];x=torch.from_numpy(image.transpose(2,0,1).copy()).cuda().float()/255;props=[]
        for model in models:
            for size in sorted(set(args.sizes+([args.coarse_size] if args.coarse_size else []))):
                coarse=size==args.coarse_size and size not in args.sizes;ntta=min(2,args.tta) if coarse else args.tta
                model.transform.min_size=(size,);model.transform.max_size=size
                if args.batch_tta:
                    with torch.autocast('cuda',dtype=torch.bfloat16):tta_results=model([transform(x,k) for k in range(ntta)])
                else:tta_results=None
                for k in range(ntta):
                    if tta_results is not None:res=tta_results[k]
                    else:
                        with torch.autocast('cuda',dtype=torch.bfloat16):res=model([transform(x,k)])[0]
                    masks=(untransform(res['masks'][:,0],k).float()*255).clamp(0,255).byte().cpu().numpy();scores=res['scores'].float().cpu().numpy();boxes=res['boxes'].float().cpu().numpy()
                    for box,score,mask in zip(boxes,scores,masks):
                        if coarse and max(box[2]-box[0],box[3]-box[1])<args.coarse_min_side:continue
                        p=make_proposal(reverse_box(box,k,h,w),score,mask)
                        if p is not None:props.append(p)
        for gamma in args.photo_gammas or []:
            photo=x.clamp(0,1).pow(gamma);views=min(2,args.tta)
            for model in models:
                model.transform.min_size=(args.photo_size,);model.transform.max_size=args.photo_size
                with torch.autocast('cuda',dtype=torch.bfloat16):photo_results=model([transform(photo,k) for k in range(views)])
                for k,res in enumerate(photo_results):
                    masks=(untransform(res['masks'][:,0],k).float()*255).clamp(0,255).byte().cpu().numpy();scores=res['scores'].float().cpu().numpy();boxes=res['boxes'].float().cpu().numpy()
                    for box,score,mask in zip(boxes,scores,masks):
                        proposal=make_proposal(reverse_box(box,k,h,w),score,mask)
                        if proposal is not None:props.append(proposal)
        if args.tile_size>0:
            ts=args.tile_size;ys=sorted(set([0,max(0,h-ts)]));xs=sorted(set([0,max(0,w-ts)]));tiles=[(yy,xx) for yy in ys for xx in xs]
            for model in models:
                model.transform.min_size=(args.tile_input,);model.transform.max_size=args.tile_input
                for start_tile in range(0,len(tiles),2):
                    tt=tiles[start_tile:start_tile+2]
                    with torch.autocast('cuda',dtype=torch.bfloat16):tile_results=model([x[:,yy:yy+ts,xx:xx+ts] for yy,xx in tt])
                    for (yy,xx),res in zip(tt,tile_results):
                        masks=(res['masks'][:,0].float()*255).clamp(0,255).byte().cpu().numpy();scores=res['scores'].float().cpu().numpy();boxes=res['boxes'].float().cpu().numpy()
                        for box,score,mask in zip(boxes,scores,masks):
                            if max(box[2]-box[0],box[3]-box[1])>ts*.65:continue
                            if (xx>0 and box[0]<3) or (yy>0 and box[1]<3) or (xx+ts<w and box[2]>ts-3) or (yy+ts<h and box[3]>ts-3):continue
                            full=np.zeros((h,w),np.uint8);full[yy:yy+mask.shape[0],xx:xx+mask.shape[1]]=mask
                            box=box+np.array([xx,yy,xx,yy]);p=make_proposal(box,score,full)
                            if p is not None:props.append(p)
        if center_model is not None:
            cp=center_proposals(center_model,image,args.center_scales,args.center_tta,.025,semantic=args.center_semantic)
            for p in cp:p['score']*=args.center_weight;p['prob']=(p['prob']*255).astype(np.uint8)
            props.extend(cp)
        total_views=len(models)*(len(args.sizes)*args.tta+len(args.photo_gammas or [])*min(2,args.tta))
        props=fuse_proposals(props,(h,w),total_views,mask_match=args.mask_match,support_weight=args.support_weight,box_iou=args.fusion_iou)
        seg_prob=None
        if seg_models:
            total=torch.zeros((1,1,h,w),device='cuda');count=0
            for model in seg_models:
                for scale in args.seg_scales:
                    hh=round(h*scale/32)*32;ww=round(w*scale/32)*32;xx=F.interpolate(x[None],(hh,ww),mode='bilinear',align_corners=False)
                    for k in range(args.seg_tta):
                        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(transform(xx,k))[:,:1].float().sigmoid()
                        total+=F.interpolate(untransform(p,k),(h,w),mode='bilinear',align_corners=False);count+=1
            seg_prob=(total/count)[0,0].cpu().numpy()
            if args.add_seg>0:
                extra_seg=[]
                n,lab,stats,_=cv2.connectedComponentsWithStats((seg_prob>.5).astype(np.uint8),8)
                for j in range(1,n):
                    xx,yy,ww,hh,area=stats[j]
                    if area<8:continue
                    box=np.array([xx,yy,xx+ww,yy+hh],np.float32)
                    if props and iou_boxes(box,np.stack([p['box'] for p in props])).max()>.3:continue
                    score=float(np.mean(seg_prob[lab==j]))*args.add_seg
                    p=make_proposal(box,score,(seg_prob*(lab==j)*255).astype(np.uint8));p['prob']=p['prob'].astype(np.float32)/255;extra_seg.append(p)
                props.extend(sorted(extra_seg,key=lambda p:p['score'],reverse=True)[:120])
        if args.cfar>0 and refiner:
            from region_proposals import intensity_boxes
            orig_boxes=np.stack([p['box'] for p in props]) if props else None
            for box in intensity_boxes(image):
                box=np.asarray(box,np.float32)
                if orig_boxes is not None and iou_boxes(box,orig_boxes).max()>.4:continue
                x0,y0,x1,y1=map(int,box);props.append({'box':box,'score':args.cfar,'roi':(x0,y0,x1,y1),'prob':np.zeros((y1-y0,x1-x0),np.float32),'is_cfar':True})
        if refiner:
            pp_sum=None;pw_sum=None;q_sum=None
            for net in [refiner]+extra_refiners:
                for context,align in [(context,align) for context in args.refine_contexts for align in ([False,True] if args.refine_align else [False])]:
                    props=refine_proposals(net,image,props,args.refine_tta,size=args.refine_size,context=context,align=align)
                    if pp_sum is None:
                        pp_sum=[np.zeros_like(p['refined_prob']) for p in props];pw_sum=[0.]*len(props);q_sum=[0.]*len(props)
                    for j,p in enumerate(props):
                        weight=max(.05,p['quality'])**2 if args.refiner_vote_quality else 1.
                        pp_sum[j]+=p['refined_prob']*weight;pw_sum[j]+=weight;q_sum[j]+=p['quality']*weight
            for j,p in enumerate(props):p['refined_prob']=pp_sum[j]/pw_sum[j];p['quality']=q_sum[j]/pw_sum[j]
        instances=[];stored=[]
        for proposal_index,p in enumerate(props):
            score=p['score'];full=np.zeros((h,w),np.float32);x0,y0,x1,y1=p['roi'];full[y0:y1,x0:x1]=p['prob']
            if seg_prob is not None:
                restriction=cv2.dilate((full>.1).astype(np.uint8),np.ones((5,5),np.uint8))
                full=(1-args.seg_blend)*full+args.seg_blend*seg_prob*restriction
            if refiner:
                x0,y0,x1,y1=p['refined_roi'];rp=np.zeros((h,w),np.float32);rp[y0:y1,x0:x1]=p['refined_prob'];blend=1. if args.missing_mask_fallback and full.max()<.05 else args.refine_blend;full=(1-blend)*full+blend*rp;score*=p['quality']**(max(1.,args.quality_weight) if p.get('is_cfar') else args.quality_weight)
                if p.get('is_cfar'):score*=float(rp[rp>.5].mean()) if (rp>.5).any() else 0
            if boundary_model is not None:full=correct_boundary(boundary_model,image,full,args.boundary_strength)
            if args.stability_weight>0:score*=float((full>.55).sum()/max(1,(full>.45).sum()))**args.stability_weight
            for cutoff in [args.threshold]+[t for t in (args.adaptive_thresholds or []) if t!=args.threshold]:
                binary=(full>cutoff).astype(np.uint8)
                if binary.sum()<5:continue
                # Keep largest connected region; neighboring instances are handled by other proposals.
                n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
                if n>2:
                    if args.center_component:
                        bx0,by0,bx1,by1=p['box'];ys,xs=np.where(binary);cx=(bx0+bx1)/2;cy=(by0+by1)/2
                        weights=np.exp(-.5*(((xs-cx)/max(2,(bx1-bx0)*.5))**2+((ys-cy)/max(2,(by1-by0)*.5))**2))
                        masses=np.bincount(labels[ys,xs],weights=weights,minlength=n);masses[0]=-1;ident=int(masses.argmax())
                    else:ident=1+int(np.argmax(stats[1:,4]))
                    binary=(labels==ident).astype(np.uint8)
                if args.fill_holes:
                    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(binary,contours,-1,1,cv2.FILLED)
                inst={'score':float(np.clip(score,0,1)),'rle':encode(binary)}
                if args.save_soft:
                    yy,xx=np.where(binary);x0=max(0,int(xx.min())-6);y0=max(0,int(yy.min())-6);x1=min(w,int(xx.max())+7);y1=min(h,int(yy.max())+7)
                    crop=full[y0:y1,x0:x1].clip(0,1);crop=crop*(1-cutoff)/(crop*(1-cutoff)+(1-crop)*cutoff+1e-8)
                    inst['_soft']=(x0,y0,x1,y1,(crop*255).clip(0,255).astype(np.uint8))
                if args.save_instance_soft:
                    yy,xx=np.where(binary);sx0=max(0,int(xx.min())-6);sy0=max(0,int(yy.min())-6);sx1=min(w,int(xx.max())+7);sy1=min(h,int(yy.max())+7)
                    crop=full[sy0:sy1,sx0:sx1].clip(0,1);crop=crop*(1-cutoff)/(crop*(1-cutoff)+(1-crop)*cutoff+1e-8)
                    inst['_instance_soft']=(sx0,sy0,sx1,sy1,np.rint(crop*255).clip(0,255).astype(np.uint8))
                if args.mask_quality:inst['_proposal']=proposal_index
                instances.append(inst)
        if mask_quality_model is not None:
            qualities=score_masks(mask_quality_model,image,instances,4)
            groups={}
            for inst,q in zip(instances,qualities):
                inst['score']*=max(.001,float(q))**args.mask_quality_weight
                groups.setdefault(inst.pop('_proposal'),[]).append((inst,q))
            selected=[]
            for options in groups.values():
                original=options[0];best=max(options,key=lambda pair:pair[1])
                selected.append((best if best[1]>original[1]+args.adaptive_margin else original)[0])
            instances=selected
        instances.sort(key=lambda x:x['score'],reverse=True)
        # Remove any duplicate instances left after mask refinement.
        from pycocotools import mask as mu
        kept=[]
        for p in instances:
            if kept and mu.iou([p['rle']],[q['rle'] for q in kept],[0]*len(kept)).max()>.5:continue
            kept.append(p)
            if len(kept)>=100:break
        if args.save_soft:
            labels=np.zeros((h,w),np.uint16);soft=np.zeros((h,w),np.uint8)
            for j in reversed(range(len(kept))):
                inst=kept[j];labels[mu.decode(inst['rle'])>0]=j+1;x0,y0,x1,y1,crop=inst.pop('_soft');soft[y0:y1,x0:x1]=np.maximum(soft[y0:y1,x0:x1],crop)
            soft_dir=Path(args.save_soft);soft_dir.mkdir(parents=True,exist_ok=True);np.savez_compressed(soft_dir/(path.stem+'.npz'),label=labels,soft=soft,confidence=np.asarray([p['score'] for p in kept],np.float32))
        if args.save_instance_soft:
            data={};boxes=[]
            for j,inst in enumerate(kept):
                sx0,sy0,sx1,sy1,crop=inst.pop('_instance_soft');boxes.append([sx0,sy0,sx1,sy1]);data['p'+str(j)]=crop
            directory=Path(args.save_instance_soft);directory.mkdir(parents=True,exist_ok=True);np.savez_compressed(directory/(path.stem+'.npz'),boxes=np.asarray(boxes,np.int32).reshape(-1,4),**data)
        write_predictions(Path(args.output)/(path.stem+'.json'),kept)
        if (i+1)%10==0:print(f'hybrid shard {args.shard}: {i+1}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    print(f'hybrid shard {args.shard}: wrote {len(paths)} in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
