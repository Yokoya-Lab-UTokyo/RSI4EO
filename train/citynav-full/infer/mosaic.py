"""RGB memory for one episode, populated only from that episode's observations."""
import numpy as np
import cv2
from PIL import Image
import sys
sys.path.insert(0,'/opt/citynav')
from citynav.geometry import view_area_corners,Pose

class Mosaic:
    def __init__(self,scene,ppm=4.):
        self.scene=scene;self.ppm=ppm
        self.image=np.zeros((int(410*ppm),int(410*ppm),3),np.uint8)
    def add(self,rgb,pose):
        x0,_,_,y1=self.scene['bounds'];p=self.ppm
        corners=view_area_corners(Pose(*pose),self.scene['ground_level'])
        dst=np.stack(((corners[:,0]-x0)*p,(y1-corners[:,1])*p),-1).astype(np.float32)
        lo=np.maximum(np.floor(dst.min(0)).astype(int),0);hi=np.minimum(np.ceil(dst.max(0)).astype(int)+1,self.image.shape[:2][::-1])
        w,h=hi-lo
        if w<=0 or h<=0:return
        src=np.array([[0,0],[rgb.shape[1]-1,0],[rgb.shape[1]-1,rgb.shape[0]-1],[0,rgb.shape[0]-1]],np.float32)
        matrix=cv2.getPerspectiveTransform(src,dst-lo.astype(np.float32))
        patch=cv2.warpPerspective(rgb,matrix,(w,h))
        mask=cv2.warpPerspective(np.ones(rgb.shape[:2],np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
        roi=self.image[lo[1]:hi[1],lo[0]:hi[0]];roi[mask]=patch[mask]
    def crop(self,center,side=160.,size=640):
        x0,_,_,y1=self.scene['bounds'];cx=(center[0]-x0)*self.ppm;cy=(y1-center[1])*self.ppm
        scale=size/(side*self.ppm)
        m=np.array([[scale,0,size/2-cx*scale],[0,scale,size/2-cy*scale]],np.float32)
        return Image.fromarray(cv2.warpAffine(self.image,m,(size,size)))
