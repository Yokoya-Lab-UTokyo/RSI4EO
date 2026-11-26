import json,os
from pathlib import Path
import cv2
import numpy as np
from pycocotools import mask as mu

def encode(mask):
    r=mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {'size':[int(x) for x in r['size']],'counts':r['counts'].decode('ascii')}
def write_predictions(path,instances):
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    with open(str(target)+'.tmp','w') as f:json.dump({'instances':instances[:100]},f)
    os.replace(str(target)+'.tmp',target)
def masks_to_instances(prob,inner=None,threshold=.5,split=False):
    binary=(prob>threshold).astype(np.uint8)
    n,label,stats,centroids=cv2.connectedComponentsWithStats(binary,8)
    instances=[]
    for j in range(1,n):
        x,y,w,h,area=stats[j]
        if area<6:continue
        m=label[y:y+h,x:x+w]==j;p=prob[y:y+h,x:x+w]
        vals=p[m];score=float(np.sqrt(np.mean(vals)*np.percentile(vals,90)))
        if score<.15:continue
        full=np.zeros(prob.shape,np.uint8);full[y:y+h,x:x+w]=m
        instances.append({'score':score,'rle':encode(full)})
    return sorted(instances,key=lambda x:x['score'],reverse=True)[:100]
