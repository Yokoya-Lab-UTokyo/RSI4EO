import argparse,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from torchvision.ops import nms
from pycocotools import mask as mu
from center_model import build_center
from refine_model import Refiner
from predict_hybrid import reverse_box,refine_proposals,fuse_proposals
from predict_seg import transform,untransform
from inference_utils import encode,write_predictions

@torch.inference_mode()
def center_proposals(model,image,scales=(1.,1.5),tta=2,threshold=.03,semantic=False):
    h,w=image.shape[:2];x=torch.from_numpy(image.transpose(2,0,1).copy()).cuda().float()[None]/255;props=[]
    for scale in scales:
        hh=round(h*scale/32)*32;ww=round(w*scale/32)*32;xx=F.interpolate(x,(hh,ww),mode='bilinear',align_corners=False)
        for k in range(tta):
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(transform(xx,k)).float()
            semantic_prob=(F.interpolate(untransform(pred[:,5:6].sigmoid(),k),(h,w),mode='bilinear',align_corners=False)[0,0]*255).byte().cpu().numpy() if semantic else None
            heat=pred[0,0].sigmoid();heat=heat*(heat==F.max_pool2d(heat[None,None],3,1,1)[0,0]);scores,inds=torch.topk(heat.flatten(),min(200,heat.numel()));keep=scores>threshold;scores=scores[keep];inds=inds[keep]
            ys=inds//heat.shape[1];xs=inds%heat.shape[1];values=pred[0,:,ys,xs].T;cx=(xs+values[:,1].sigmoid())*2;cy=(ys+values[:,2].sigmoid())*2;bw=values[:,3].clamp(-3,4).exp()*32;bh=values[:,4].clamp(-3,4).exp()*32
            boxes=torch.stack([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],1);boxes[:,[0,2]]/=ww/w;boxes[:,[1,3]]/=hh/h
            for box,score in zip(boxes.cpu().numpy(),scores.cpu().numpy()):
                box=reverse_box(box,k,h,w);box[[0,2]]=np.clip(box[[0,2]],0,w);box[[1,3]]=np.clip(box[[1,3]],0,h)
                if min(box[2]-box[0],box[3]-box[1])<2:continue
                x0,y0=np.floor(box[:2]).astype(int);x1,y1=np.ceil(box[2:]).astype(int)
                props.append({'box':box.astype(np.float32),'score':float(score),'roi':(x0,y0,x1,y1),'prob':semantic_prob[y0:y1,x0:x1].copy() if semantic else np.zeros((y1-y0,x1-x0),np.uint8),'n':1})
    return fuse_proposals(props,(h,w),len(scales)*tta)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--weights',default='weights/center_pseudo.pt');p.add_argument('--refiner',default='weights/refine_pseudo1_s10000.pt');p.add_argument('--scales',nargs='+',type=float,default=[1,1.5]);p.add_argument('--tta',type=int,default=2);p.add_argument('--refine-tta',type=int,default=4);p.add_argument('--score',type=float,default=.03);p.add_argument('--threshold',type=float,default=.5);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--refine-contexts',nargs='+',type=float,default=[2.1]);p.add_argument('--boundary');p.add_argument('--boundary-strength',type=float,default=.5);a=p.parse_args();torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True
    ck=torch.load(a.weights,map_location='cpu',weights_only=False);model=build_center(False,ck.get('args',{}).get('arch','r34'));model.load_state_dict(ck['model']);model.cuda().eval();ck=torch.load(a.refiner,map_location='cpu',weights_only=False);refiner=Refiner(False,ck.get('args',{}).get('arch','r18'));refiner.load_state_dict(ck['model']);refiner.contrast=ck.get('args',{}).get('contrast',False);refiner.cuda().eval();paths=sorted(Path(a.input).glob('*.jpg'))[a.shard::a.shards];start=time.time()
    boundary_model=None
    if a.boundary:
        from boundary_refine import load_boundary,correct_boundary
        boundary_model=load_boundary(a.boundary)
    for i,path in enumerate(paths):
        im=cv2.imread(str(path));props=center_proposals(model,im,a.scales,a.tta,a.score);summed=None;qs=None
        for context in a.refine_contexts:
            props=refine_proposals(refiner,im,props,a.refine_tta,context=context)
            if summed is None:summed=[np.zeros_like(p['refined_prob']) for p in props];qs=[0.]*len(props)
            for j,prop in enumerate(props):summed[j]+=prop['refined_prob'];qs[j]+=prop['quality']
        for j,prop in enumerate(props):prop['refined_prob']=summed[j]/len(a.refine_contexts);prop['quality']=qs[j]/len(a.refine_contexts)
        instances=[]
        for prop in props:
            x0,y0,x1,y1=prop['refined_roi'];soft=prop['refined_prob']
            if boundary_model is not None:
                full=np.zeros(im.shape[:2],np.float32);full[y0:y1,x0:x1]=soft;full=correct_boundary(boundary_model,im,full,a.boundary_strength);soft=full[y0:y1,x0:x1]
            mask=(soft>a.threshold).astype(np.uint8);n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
            if n<2:continue
            if n>2:mask=(labels==1+np.argmax(stats[1:,4])).astype(np.uint8)
            if mask.sum()<5:continue
            full=np.zeros(im.shape[:2],np.uint8);full[y0:y1,x0:x1]=mask;score=prop['score']*prop['quality']**.25*float(soft[mask>0].mean())**.5
            instances.append({'score':score,'rle':encode(full)})
        instances.sort(key=lambda x:x['score'],reverse=True);kept=[]
        for inst in instances:
            if kept and mu.iou([inst['rle']],[p['rle'] for p in kept],[0]*len(kept)).max()>.5:continue
            kept.append(inst)
            if len(kept)>=100:break
        write_predictions(Path(a.output)/(path.stem+'.json'),kept)
        if (i+1)%25==0:print(f'center shard {a.shard}: {i+1}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    print(f'center shard {a.shard} wrote {len(paths)} in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
