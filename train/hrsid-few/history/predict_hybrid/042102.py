"""Neural instance predictions with optional augmentation, pixel fusion and ROI refinement."""
import argparse,time,json,math
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from det_model import build_detector as build_base_detector
def build_detector(pretrained,size,arch):
    if arch in ('dino','dino_ft'):
        from det_dino import build_dino_detector
        return build_dino_detector(pretrained,size,arch=='dino_ft')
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

def fuse_proposals(props,shape,total=1):
    if not props:return []
    props=sorted(props,key=lambda p:p['score'],reverse=True);out=[]
    while props and len(out)<150:
        anchor=props[0];boxes=np.stack([p['box'] for p in props]);ious=iou_boxes(anchor['box'],boxes);inds=np.where(ious>.5)[0];inds=inds if len(inds) else np.array([0]);group=[props[i] for i in inds];selected=set(inds.tolist());props=[p for i,p in enumerate(props) if i not in selected]
        weights=np.array([g['score'] for g in group]);box=np.average(np.stack([g['box'] for g in group]),axis=0,weights=weights)
        x0=min(g['roi'][0] for g in group);y0=min(g['roi'][1] for g in group);x1=max(g['roi'][2] for g in group);y1=max(g['roi'][3] for g in group)
        prob=np.zeros((y1-y0,x1-x0),np.float32)
        for weight,g in zip(weights,group):
            gx0,gy0,gx1,gy1=g['roi'];prob[gy0-y0:gy1-y0,gx0-x0:gx1-x0]+=g['prob'].astype(np.float32)/255*weight
        prob/=weights.sum()
        # A small support adjustment keeps unique predictions while rewarding stable detections.
        score=float(weights.mean()*(.7+.3*min(len(group)/total,1)))
        out.append({'box':box,'score':score,'roi':(x0,y0,x1,y1),'prob':prob,'n':len(group)})
    return out

@torch.inference_mode()
def refine_proposals(model,image,props,tta=2,size=192):
    h,w=image.shape[:2];inputs=[];mats=[];bounds=[]
    gray=image[:,:,0].astype(np.float32)/255
    for p in props:
        x0,y0,x1,y1=p['box'];bw=max(3,x1-x0);bh=max(3,y1-y0);cx=(x0+x1)/2;cy=(y0+y1)/2;side=max(16,max(bw,bh)*2.1);scale=size/side
        mat=np.array([[scale,0,size/2-scale*cx],[0,scale,size/2-scale*cy]],dtype=np.float32)
        crop=cv2.warpAffine(gray,mat,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        prompt=np.zeros((size,size),np.float32);px=int(size/2-bw*scale/2);py=int(size/2-bh*scale/2);qx=int(size/2+bw*scale/2);qy=int(size/2+bh*scale/2);prompt[max(0,py):min(size,qy),max(0,px):min(size,qx)]=1
        inputs.append(np.stack([crop,crop,prompt]));mats.append(mat)
    if not inputs:return props
    for start in range(0,len(inputs),32):
        batch=torch.from_numpy(np.stack(inputs[start:start+32])).cuda();preds=[];qualities=[]
        for k in range(tta):
            with torch.autocast('cuda',dtype=torch.bfloat16):logits,quality=model(transform(batch,k))
            preds.append(untransform(logits.float().sigmoid(),k));qualities.append(quality.float().sigmoid())
        pred=torch.stack(preds).mean(0)[:,0].cpu().numpy();quality=torch.stack(qualities).mean(0)[:,0].cpu().numpy()
        for j,(prob,q) in enumerate(zip(pred,quality),start):
            pp=cv2.warpAffine(prob,mats[j],(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            # Keep the instance corresponding to the proposal center if spurious islands occur.
            box=props[j]['box'];x0=max(0,int(box[0])-int(max(box[2]-box[0],box[3]-box[1])*.4)-3);y0=max(0,int(box[1])-int(max(box[2]-box[0],box[3]-box[1])*.4)-3);x1=min(w,int(box[2])+int(max(box[2]-box[0],box[3]-box[1])*.4)+3);y1=min(h,int(box[3])+int(max(box[2]-box[0],box[3]-box[1])*.4)+3)
            props[j]['refined_roi']=(x0,y0,x1,y1);props[j]['refined_prob']=pp[y0:y1,x0:x1];props[j]['quality']=float(q)
    return props

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--weights',nargs='+',default=['weights/det_r50.pt']);ap.add_argument('--sizes',nargs='+',type=int,default=[800,1200]);ap.add_argument('--tta',type=int,default=2);ap.add_argument('--seg-weights',nargs='*');ap.add_argument('--seg-scales',nargs='+',type=float,default=[1]);ap.add_argument('--seg-tta',type=int,default=2);ap.add_argument('--seg-blend',type=float,default=.5);ap.add_argument('--add-seg',type=float,default=0.);ap.add_argument('--refiner');ap.add_argument('--refine-tta',type=int,default=2);ap.add_argument('--refine-blend',type=float,default=1.);ap.add_argument('--quality-weight',type=float,default=0.);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--score',type=float,default=.02);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--save-proposals');ap.add_argument('--cfar',type=float,default=0.);ap.add_argument('--center-weights');ap.add_argument('--center-weight',type=float,default=.8);ap.add_argument('--refiners',nargs='*');ap.add_argument('--batch-tta',action='store_true');args=ap.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    models=[]
    for weight in args.weights:
        ck=torch.load(weight,map_location='cpu',weights_only=False);model=build_detector(False,args.sizes[0],ck.get('args',{}).get('arch','r50'));model.load_state_dict(ck.get('model',ck),strict=False);model.roi_heads.score_thresh=args.score;models.append(model.cuda().eval())
    seg_models=[]
    for weight in args.seg_weights or []:
        ck=torch.load(weight,map_location='cpu',weights_only=False);model=build_seg(False,ck.get('args',{}).get('arch','r34'));model.load_state_dict(ck.get('model',ck),strict=False);seg_models.append(model.cuda().eval())
    refiner=None
    if args.refiner:
        ck=torch.load(args.refiner,map_location='cpu',weights_only=False);refiner=Refiner(False,ck.get('args',{}).get('arch','r18'));refiner.load_state_dict(ck['model']);refiner.cuda().eval()
    extra_refiners=[]
    for weight in args.refiners or []:
        ck=torch.load(weight,map_location='cpu',weights_only=False);net=Refiner(False,ck.get('args',{}).get('arch','r18'));net.load_state_dict(ck['model']);extra_refiners.append(net.cuda().eval())
    center_model=None
    if args.center_weights:
        from center_model import CenterNet
        from predict_center import center_proposals
        center_model=CenterNet(False);center_model.load_state_dict(torch.load(args.center_weights,map_location='cpu',weights_only=False)['model']);center_model.cuda().eval()
    paths=sorted(Path(args.input).glob('*.jpg'))[args.shard::args.shards];Path(args.output).mkdir(parents=True,exist_ok=True);start=time.time()
    for i,path in enumerate(paths):
        image=cv2.imread(str(path));h,w=image.shape[:2];x=torch.from_numpy(image.transpose(2,0,1).copy()).cuda().float()/255;props=[]
        for model in models:
            for size in args.sizes:
                model.transform.min_size=(size,);model.transform.max_size=size
                if args.batch_tta:
                    with torch.autocast('cuda',dtype=torch.bfloat16):tta_results=model([transform(x,k) for k in range(args.tta)])
                else:tta_results=None
                for k in range(args.tta):
                    if tta_results is not None:res=tta_results[k]
                    else:
                        with torch.autocast('cuda',dtype=torch.bfloat16):res=model([transform(x,k)])[0]
                    masks=(untransform(res['masks'][:,0],k).float()*255).clamp(0,255).byte().cpu().numpy();scores=res['scores'].float().cpu().numpy();boxes=res['boxes'].float().cpu().numpy()
                    for box,score,mask in zip(boxes,scores,masks):
                        p=make_proposal(reverse_box(box,k,h,w),score,mask)
                        if p is not None:props.append(p)
        if center_model is not None:
            cp=center_proposals(center_model,image,[1.,1.5],2,.025)
            for p in cp:p['score']*=args.center_weight;p['prob']=(p['prob']*255).astype(np.uint8)
            props.extend(cp)
        props=fuse_proposals(props,(h,w),len(models)*len(args.sizes)*args.tta)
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
            props=refine_proposals(refiner,image,props,args.refine_tta)
            if extra_refiners:
                pp_sum=[p['refined_prob'].copy() for p in props];q_sum=[p['quality'] for p in props]
                for net in extra_refiners:
                    props=refine_proposals(net,image,props,args.refine_tta)
                    for j,p in enumerate(props):pp_sum[j]+=p['refined_prob'];q_sum[j]+=p['quality']
                for j,p in enumerate(props):p['refined_prob']=pp_sum[j]/(len(extra_refiners)+1);p['quality']=q_sum[j]/(len(extra_refiners)+1)
        instances=[];stored=[]
        for p in props:
            score=p['score'];full=np.zeros((h,w),np.float32);x0,y0,x1,y1=p['roi'];full[y0:y1,x0:x1]=p['prob']
            if seg_prob is not None:
                restriction=cv2.dilate((full>.1).astype(np.uint8),np.ones((5,5),np.uint8))
                full=(1-args.seg_blend)*full+args.seg_blend*seg_prob*restriction
            if refiner:
                x0,y0,x1,y1=p['refined_roi'];rp=np.zeros((h,w),np.float32);rp[y0:y1,x0:x1]=p['refined_prob'];full=(1-args.refine_blend)*full+args.refine_blend*rp;score*=p['quality']**(max(1.,args.quality_weight) if p.get('is_cfar') else args.quality_weight)
                if p.get('is_cfar'):score*=float(rp[rp>.5].mean()) if (rp>.5).any() else 0
            binary=(full>args.threshold).astype(np.uint8)
            if binary.sum()<5:continue
            # Keep largest connected region; neighboring instances are handled by other proposals.
            n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
            if n>2:binary=(labels==1+np.argmax(stats[1:,4])).astype(np.uint8)
            instances.append({'score':float(np.clip(score,0,1)),'rle':encode(binary)})
        instances.sort(key=lambda x:x['score'],reverse=True)
        # Remove any duplicate instances left after mask refinement.
        from pycocotools import mask as mu
        kept=[]
        for p in instances:
            if kept and mu.iou([p['rle']],[q['rle'] for q in kept],[0]*len(kept)).max()>.5:continue
            kept.append(p)
            if len(kept)>=100:break
        write_predictions(Path(args.output)/(path.stem+'.json'),kept)
        if (i+1)%10==0:print(f'hybrid shard {args.shard}: {i+1}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    print(f'hybrid shard {args.shard}: wrote {len(paths)} in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
