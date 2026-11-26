import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from pycocotools import mask as mu
from refine_model import Refiner
from predict_hybrid import refine_proposals
from inference_utils import encode,write_predictions
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--pred',required=True);p.add_argument('--output',required=True);p.add_argument('--refiner',required=True);p.add_argument('--tta',type=int,default=4);p.add_argument('--score',type=float,default=.1);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True;model=Refiner(False);ck=torch.load(a.refiner,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);model.cuda().eval();paths=sorted(Path(a.pred).glob('*.json'))[a.shard::a.shards];start=time.time()
    for i,path in enumerate(paths):
        image=cv2.imread(str(Path(a.input)/(path.stem+'.jpg')));h,w=image.shape[:2];instances=json.load(open(path))['instances'];props=[]
        for inst in instances:
            if inst['score']<a.score:continue
            box=mu.toBbox(inst['rle']);box[2:]+=box[:2];props.append({'box':box.astype(np.float32),'score':inst['score']})
        props=refine_proposals(model,image,props,tta=a.tta);new=[]
        for prop in props:
            x0,y0,x1,y1=prop['refined_roi'];soft=prop['refined_prob'];mask=(soft>.5).astype(np.uint8)
            n,label,stats,_=cv2.connectedComponentsWithStats(mask,8)
            if n<2:continue
            if n>2:mask=(label==1+np.argmax(stats[1:,4])).astype(np.uint8)
            if mask.sum()<5:continue
            full=np.zeros((h,w),np.uint8);full[y0:y1,x0:x1]=mask
            new.append({'score':float(prop['score']),'quality':prop['quality'],'mask_confidence':float(soft[mask>0].mean()),'rle':encode(full)})
        new.sort(key=lambda x:x['score'],reverse=True);keep=[]
        for inst in new:
            if keep and mu.iou([inst['rle']],[k['rle'] for k in keep],[0]*len(keep)).max()>.5:continue
            keep.append(inst)
        write_predictions(Path(a.output)/path.name,keep)
        if (i+1)%100==0:print(f'refine {a.shard}: {i+1}/{len(paths)} {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
