"""Optional intensity proposals; all accepted masks and ship confidences come from trained networks."""
import cv2,numpy as np
from torchvision.ops import nms
import torch

def intensity_boxes(image,limit=300):
    gray=image[:,:,0].astype(np.float32);smooth=cv2.GaussianBlur(gray,(3,3),.6);background=cv2.blur(smooth,(51,51));contrast=smooth-background
    boxes=[];scores=[]
    for threshold in [50,90,150]:
        binary=((smooth>threshold)&(contrast>25)).astype(np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,labels,stats,centers=cv2.connectedComponentsWithStats(binary,8)
        for j,(x,y,w,h,area) in enumerate(stats[1:],1):
            if area<7 or min(w,h)<2 or max(w,h)>450 or area>20000:continue
            if max(w,h)/max(1,min(w,h))>18:continue
            mask=labels[y:y+h,x:x+w]==j
            score=float(contrast[y:y+h,x:x+w][mask].mean())*min(area,200)**.15
            boxes.append([max(0,x-2),max(0,y-2),min(image.shape[1],x+w+2),min(image.shape[0],y+h+2)]);scores.append(score)
    if not boxes:return []
    boxes=np.asarray(boxes,np.float32);scores=np.asarray(scores,np.float32);keep=nms(torch.from_numpy(boxes),torch.from_numpy(scores),.4).numpy()[:limit]
    return boxes[keep].tolist()
