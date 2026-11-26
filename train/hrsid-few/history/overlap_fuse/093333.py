"""Fuse trained-network predictions in the exactly overlapping pixels of neighboring chips."""
import argparse,json,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from pycocotools import mask as mu
from inference_utils import encode,write_predictions

def coords(name):
    parts=Path(name).stem.split('_')
    if len(parts)!=5:return None
    try:y0,y1,x0,x1=map(int,parts[1:])
    except ValueError:return None
    return parts[0],y0,x0,y1-y0,x1-x0

def fuse(input_dir,output_dir,neighbor_weight=.9,visual=False,mode='average'):
    groups=defaultdict(list);cache={}
    paths=sorted(Path(input_dir).glob('*.jpg'));geometry={path.stem:coords(path.name) for path in paths}
    if visual:
        from visual_overlap import infer_geometry
        inferred=infer_geometry(paths,geometry)
        for key,value in inferred.items():
            if geometry[key] is None:geometry[key]=value
    for path in paths:
        p=geometry[path.stem]
        if p is None:continue
        target=Path(output_dir)/(path.stem+'.json')
        if not target.exists():continue
        predictions=json.load(open(target)).get('instances',[]);cache[path.stem]=predictions;groups[p[0]].append((path.stem,p))
    changed=0
    for scene,images in groups.items():
        for name,(_,y,x,h,w) in images:
            proposals=[]
            for other,(_,oy,ox,oh,ow) in images:
                dy=oy-y;dx=ox-x
                if abs(dy)>=h or abs(dx)>=w:continue
                for inst in cache[other]:
                    bb=mu.toBbox(inst['rle']);bx,by,bw,bh=bb
                    if bx+dx+bw<=0 or by+dy+bh<=0 or bx+dx>=w or by+dy>=h:continue
                    if other==name:
                        proposals.append({'score':inst['score'],'rle':inst['rle'],'weight':1.,'origin':name});continue
                    # A neighbor must see the whole instance away from its own image edge.
                    if bx<2 or by<2 or bx+bw>ow-2 or by+bh>oh-2:continue
                    mask=mu.decode(inst['rle']);full=np.zeros((h,w),np.uint8)
                    tx0=max(0,dx);ty0=max(0,dy);tx1=min(w,dx+ow);ty1=min(h,dy+oh)
                    full[ty0:ty1,tx0:tx1]=mask[ty0-dy:ty1-dy,tx0-dx:tx1-dx]
                    if full.sum()<5:continue
                    proposals.append({'score':float(inst['score'])*neighbor_weight,'rle':encode(full),'weight':1.1,'origin':other})
            if mode=='add':
                result=[{'score':p['score'],'rle':p['rle']} for p in proposals if p['origin']==name]
                extras=sorted((p for p in proposals if p['origin']!=name),key=lambda p:p['score'],reverse=True)
                for proposal in extras:
                    if result and mu.iou([proposal['rle']],[p['rle'] for p in result],[0]*len(result)).max()>.25:continue
                    result.append({'score':proposal['score'],'rle':proposal['rle']})
                result.sort(key=lambda p:p['score'],reverse=True)
                write_predictions(Path(output_dir)/(name+'.json'),result[:100]);changed+=1
                continue
            proposals.sort(key=lambda p:p['score'],reverse=True);result=[]
            while proposals and len(result)<100:
                anchor=proposals[0];ious=mu.iou([anchor['rle']],[p['rle'] for p in proposals],[0]*len(proposals))[0];indices=np.where(ious>.45)[0];indices=indices if len(indices) else np.array([0]);group=[proposals[i] for i in indices];selected=set(indices.tolist());proposals=[p for i,p in enumerate(proposals) if i not in selected]
                if len(group)==1:result.append({'score':anchor['score'],'rle':anchor['rle']});continue
                masks=[mu.decode(p['rle']).astype(np.float32) for p in group];weights=np.array([p['score']*p['weight'] for p in group]);soft=np.average(np.stack(masks),axis=0,weights=weights)
                result.append({'score':max(p['score'] for p in group),'rle':encode(soft>=.5)})
            write_predictions(Path(output_dir)/(name+'.json'),result);changed+=1
    print(f'Overlap consistency processed {changed} images',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--neighbor-weight',type=float,default=.9);a=p.parse_args();fuse(a.input,a.output,a.neighbor_weight)
