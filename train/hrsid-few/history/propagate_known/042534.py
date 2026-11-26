"""Transfer supplied annotations only into their exact overlapping pixels in unlabeled chips."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from pycocotools import mask as mu
from overlap_fuse import coords
p=argparse.ArgumentParser();p.add_argument('--pseudo',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
coco=json.load(open('/app/data/train/annotations.json'));known=defaultdict(list)
for im in coco['images']:
    co=coords(im['file_name'])
    if not co:continue
    masks=[mu.decode(mu.merge(mu.frPyObjects(ann['segmentation'],800,800))) for ann in coco['annotations'] if ann['image_id']==im['id']]
    known[co[0]].append((co,masks))
changed=0;transferred=0
for path in sorted(Path(a.pseudo).glob('*.npz')):
    obj=np.load(path);label=obj['label'].copy();conf=obj['confidence'].tolist();co=coords(path.name)
    if co and co[0] in known:
        _,y,x,h,w=co
        for (_,sy,sx,sh,sw),masks in known[co[0]]:
            dy=sy-y;dx=sx-x
            if abs(dy)>=h or abs(dx)>=w:continue
            tx0=max(0,dx);ty0=max(0,dy);tx1=min(w,dx+sw);ty1=min(h,dy+sh)
            # Known background removes unsupported teacher pixels in the shared strip.
            region=label[ty0:ty1,tx0:tx1].copy();label[ty0:ty1,tx0:tx1]=0
            for m in masks:
                shared=m[ty0-dy:ty1-dy,tx0-dx:tx1-dx]
                if shared.sum()<5:continue
                # Join any corresponding teacher mask extending beyond the shared strip.
                ids,cnt=np.unique(region[shared>0],return_counts=True);candidate=[(n,int(i)) for i,n in zip(ids,cnt) if 0<i<65535]
                ident=max(candidate)[1] if candidate else len(conf)+1
                if not candidate:conf.append(1.)
                else:conf[ident-1]=1.
                dest=label[ty0:ty1,tx0:tx1];dest[shared>0]=ident;transferred+=1
            changed+=1
    # Reindex retained pseudo and transferred masks, preserving ignore pixels.
    final=np.zeros_like(label);final[label==65535]=65535;new_conf=[]
    for k in np.unique(label):
        if k==0 or k==65535:continue
        if (label==k).sum()<5:continue
        new_conf.append(conf[k-1] if k<=len(conf) else 1.);final[label==k]=len(new_conf)
    np.savez_compressed(out/path.name,label=final,confidence=np.asarray(new_conf,np.float32))
print('overlap regions updated',changed,'known ship masks transferred',transferred)
