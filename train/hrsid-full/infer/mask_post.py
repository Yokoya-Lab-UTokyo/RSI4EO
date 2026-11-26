"""Optional topology cleanup of masks predicted by the neural networks."""
import cv2
import numpy as np

def clean_mask(mask,largest=False,fill_holes=False):
    mask=np.ascontiguousarray(mask,dtype=np.uint8)
    if largest and mask.any():
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        if n>2:
            keep=1+int(stats[1:,cv2.CC_STAT_AREA].argmax())
            mask=(labels==keep).astype(np.uint8)
    if fill_holes and mask.any():
        inverse=1-np.pad(mask,1)
        cv2.floodFill(inverse,None,(0,0),0)
        mask|=inverse[1:-1,1:-1]
    return mask
