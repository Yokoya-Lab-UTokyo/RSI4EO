import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import sys
sys.path.insert(0,'/opt/citynav')
import json
import argparse
import time
import numpy as np
import cv2
import torch
from transformers import AutoModel
from citynav.render import Scene
from citynav.geometry import Pose
from common import GRID,METRES

class VisionEncoder:
    def __init__(self,device='cuda'):
        self.device=device
        self.model=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',dtype=torch.bfloat16).to(device).eval()
        self.mean=torch.tensor([.430,.411,.296],device=device)[None,:,None,None]
        self.std=torch.tensor([.213,.156,.143],device=device)[None,:,None,None]
    @torch.inference_mode()
    def tensor(self,images):
        x=torch.from_numpy(np.stack(images)).to(self.device).permute(0,3,1,2).float()/255
        x=((x-self.mean)/self.std).to(torch.bfloat16)
        out=self.model(x).last_hidden_state[:,5:]
        return out.transpose(1,2).reshape(-1,1024,x.shape[-2]//16,x.shape[-1]//16)
    @torch.inference_mode()
    def __call__(self,images,bs=16):
        outputs=[]
        for i in range(0,len(images),bs):
            out=self.tensor(images[i:i+bs])
            outputs.append(out.float().cpu().numpy())
        return np.concatenate(outputs)

def main():
    global GRID
    ap=argparse.ArgumentParser();ap.add_argument('--size',type=int,default=80);ap.add_argument('--cache',default='/app/cache');a=ap.parse_args();GRID=a.size;os.makedirs(a.cache,exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(1)
    enc=VisionEncoder();scenes=json.load(open('/app/data/train/scenes.json'));t=time.time()
    for name,info in scenes.items():
        sc=Scene('/app/data/train/scenes/'+name,load_gsam=False);x0,_,_,y1=sc.bounds
        centres=[(x0+x,y1-y) for y in np.arange(25,426,50) for x in np.arange(25,426,50)]
        imgs=[sc.crop_rgb(Pose(x,y,sc.ground_level+50,np.pi/2),512) for x,y in centres]
        fs=enc(imgs)
        whole=np.zeros((GRID,GRID,1024),np.float32);weight=np.zeros((GRID,GRID,1),np.float32)
        cols,rows=np.meshgrid(np.arange(GRID)+.5,np.arange(GRID)+.5)
        for (x,y),feat in zip(centres,fs):
            mx=((x0+cols*410/GRID-(x-50))/100*32-.5).astype(np.float32)
            my=(((y+50)-(y1-rows*410/GRID))/100*32-.5).astype(np.float32)
            mask=((mx>=1)&(mx<=30)&(my>=1)&(my<=30))[...,None]
            # cv2 remap supports at most 512 channels in one operation.
            f=np.concatenate([cv2.remap(feat[j:j+128].transpose(1,2,0),mx,my,cv2.INTER_LINEAR) for j in range(0,1024,128)],-1)
            whole+=f*mask;weight+=mask
        whole/=np.maximum(weight,1)
        np.save(a.cache+'/vision_'+name+'.npy',whole.transpose(2,0,1).astype(np.float16))
        print(name,round(time.time()-t,1),flush=True)

if __name__=='__main__':main()
