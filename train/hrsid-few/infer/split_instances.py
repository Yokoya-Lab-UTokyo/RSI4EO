"""Decode separate instances from neural foreground and interior predictions."""
import cv2,numpy as np
from skimage.segmentation import watershed
from inference_utils import encode

def split_instances(prob,inner,threshold=.5,core_threshold=.65):
    foreground=(prob>threshold).astype(np.uint8);n,labels,stats,_=cv2.connectedComponentsWithStats(foreground,8);result=[]
    for j in range(1,n):
        x,y,w,h,area=stats[j]
        if area<5:continue
        mask=labels[y:y+h,x:x+w]==j;ip=inner[y:y+h,x:x+w];fp=prob[y:y+h,x:x+w]
        core=((ip>core_threshold)&mask).astype(np.uint8)
        nn,markers,st,_=cv2.connectedComponentsWithStats(core,8)
        valid=[k for k in range(1,nn) if st[k,4]>=3]
        if len(valid)>1:
            seeds=np.zeros(mask.shape,np.int32)
            for idx,k in enumerate(valid,1):seeds[markers==k]=idx
            parts=watershed(-ip.astype(np.float64),seeds,mask=mask)
            local=[parts==k for k in range(1,len(valid)+1)]
        else:local=[mask]
        for m in local:
            if m.sum()<5:continue
            score=float(np.sqrt(fp[m].mean()*np.percentile(fp[m],90)))
            full=np.zeros(prob.shape,np.uint8);full[y:y+h,x:x+w]=m
            result.append({'score':score,'rle':encode(full)})
    result.sort(key=lambda x:x['score'],reverse=True)
    return result[:100]
