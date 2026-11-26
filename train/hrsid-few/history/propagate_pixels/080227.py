"""Transfer the provided labels only where the underlying image pixels match exactly."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np
from pycocotools import mask as mu
from overlap_fuse import coords
from visual_overlap import infer_geometry

p=argparse.ArgumentParser();p.add_argument('--pseudo',required=True);p.add_argument('--out',required=True);a=p.parse_args()
source=Path(a.pseudo);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
train=sorted(Path('/app/data/train/images').glob('*.jpg'));unlabeled=sorted(Path('/app/data/unlabeled/images').glob('*.jpg'))
geometry=infer_geometry(train+unlabeled,{})
coco=json.load(open('/app/data/train/annotations.json'));by_name={im['file_name']:im for im in coco['images']};known=[]
for path in train:
    im=by_name[path.name];image=cv2.imread(str(path),0)
    masks=[mu.decode(mu.merge(mu.frPyObjects(ann['segmentation'],800,800))) for ann in coco['annotations'] if ann['image_id']==im['id']]
    known.append((path,image,masks,coords(path.name),geometry.get(path.stem)))
regions=transferred=added=written=0
for path in unlabeled:
    filename=source/(path.stem+'.npz');existing=filename.exists()
    if existing:
        obj=np.load(filename);label=obj['label'].copy();confidence=obj['confidence'].tolist();soft=obj['soft'].copy() if 'soft' in obj else None
    else:label=np.full((800,800),65535,np.uint16);confidence=[];soft=None
    meta=coords(path.name);pixel=geometry.get(path.stem);image=None;changed=False
    for target,reference,masks,ref_meta,ref_pixel in known:
        shifts=[]
        for ours,theirs in [(meta,ref_meta),(pixel,ref_pixel)]:
            if ours is None or theirs is None or ours[0]!=theirs[0]:continue
            dy=theirs[1]-ours[1];dx=theirs[2]-ours[2]
            if abs(dy)<800 and abs(dx)<800 and (dy,dx) not in shifts:shifts.append((dy,dx))
        for dy,dx in shifts:
            x0=max(0,dx);y0=max(0,dy);x1=min(800,dx+800);y1=min(800,dy+800)
            if image is None:image=cv2.imread(str(path),0)
            if not np.array_equal(image[y0:y1,x0:x1],reference[y0-dy:y1-dy,x0-dx:x1-dx]):continue
            region=label[y0:y1,x0:x1].copy();label[y0:y1,x0:x1]=0
            if soft is not None:soft[y0:y1,x0:x1]=0
            for mask in masks:
                shared=mask[y0-dy:y1-dy,x0-dx:x1-dx]
                if shared.sum()<5:continue
                ids,counts=np.unique(region[shared>0],return_counts=True)
                candidates=[(int(n),int(i)) for i,n in zip(ids,counts) if 0<i<65535]
                ident=max(candidates)[1] if candidates else len(confidence)+1
                if candidates:confidence[ident-1]=1.
                else:confidence.append(1.)
                dest=label[y0:y1,x0:x1];dest[shared>0]=ident
                if soft is not None:soft[y0:y1,x0:x1][shared>0]=255
                transferred+=1
            regions+=1;changed=True
    if not existing and (not changed or not confidence):continue
    final=np.zeros_like(label);final[label==65535]=65535;conf=[]
    for k in np.unique(label):
        if k==0 or k==65535 or (label==k).sum()<5:continue
        conf.append(confidence[k-1]);final[label==k]=len(conf)
    extra={'soft':soft} if soft is not None else {}
    np.savez_compressed(out/(path.stem+'.npz'),label=final,confidence=np.asarray(conf,np.float32),**extra)
    written+=1;added+=not existing
summary={'images':written,'verified_regions':regions,'transferred_masks':transferred,'new_images_with_known_masks':added}
(out/'transfer_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
