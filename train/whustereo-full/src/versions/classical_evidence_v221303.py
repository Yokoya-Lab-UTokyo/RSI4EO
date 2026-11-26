"""Optional per-pair correspondence evidence for a trained neural predictor."""
import cv2
import numpy as np
cv2.setNumThreads(1)

def classical_disparity(left, right):
    images=[np.clip((x*.18+.5)*255,0,255).astype(np.uint8) for x in (left,right)]
    images=[cv2.copyMakeBorder(x,0,0,160,160,cv2.BORDER_REPLICATE) for x in images]
    matcher=cv2.StereoSGBM_create(minDisparity=-160,numDisparities=256,blockSize=9,
        P1=648,P2=2592,disp12MaxDiff=1,uniquenessRatio=5,speckleWindowSize=0,
        preFilterCap=31,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return matcher.compute(*images).astype(np.float32)[:,160:160+left.shape[1]]/16

def auxiliary_features(disparity, physical):
    valid=disparity>-160
    offset=float(np.median((physical-disparity)[valid])) if valid.any() else 0.
    residual=np.where(valid,(disparity+offset-physical)/16,0).clip(-4,4)
    return np.stack([residual,valid.astype(np.float32)]).astype(np.float32)
