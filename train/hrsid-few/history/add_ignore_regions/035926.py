import argparse,json
from pathlib import Path
import numpy as np
from pycocotools import mask as mu
p=argparse.ArgumentParser();p.add_argument('--pseudo',required=True);p.add_argument('--pred',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);num=0;total=0
for path in sorted(Path(a.pseudo).glob('*.npz')):
    obj=np.load(path);label=obj['label'].copy();conf=obj['confidence'];pred=json.load(open(Path(a.pred)/(path.stem+'.json')))['instances'];ignore=np.zeros(label.shape,bool)
    for ann in pred:
        if ann['score']<.06:continue
        m=mu.decode(ann['rle']);area=m.sum()
        if area<5:continue
        overlap=np.logical_and(m,label>0).sum()/area
        if overlap>.35:continue
        x,y,w,h=np.round(mu.toBbox(ann['rle'])).astype(int);margin=3
        ignore[max(0,y-margin):min(800,y+h+margin),max(0,x-margin):min(800,x+w+margin)]=True
        num+=1
    label[ignore & (label==0)]=65535
    np.savez_compressed(out/path.name,label=label,confidence=conf);total+=1
print('uncertain boxes',num,'images',total)
