"""Convert provided training labels and public geometry into compact arrays."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from common import spatial_features,goal_pixel,DEV_SCENES

def process_scene(args):
    name,eps,scene=args
    n=len(eps);bases=[];lms=[];goals=[];gt=[];gs=[]
    cv2.setNumThreads(1)
    z=np.load('/app/data/train/scenes/'+name+'/gsam.npz')
    for idx,e in eps:
        b,l=spatial_features(e,scene);bases.append(b);lms.append(l);goals.append(goal_pixel(e,scene))
        ts=np.zeros((240,240),np.float32);ss=ts.copy()
        k=e['target'].replace('/',' ').lower()
        if k in z:ts=z[k].astype(np.float32)
        for p in e['surroundings']:
            k=p.replace('/',' ').lower()
            if k in z:ss=np.maximum(ss,z[k])
        gt.append(cv2.resize(ts,(80,80),interpolation=cv2.INTER_AREA))
        gs.append(cv2.resize(ss,(80,80),interpolation=cv2.INTER_AREA))
    np.savez('/app/cache/geometry_'+name+'.npz',ids=np.array([i for i,e in eps]),base=np.array(bases,np.float16),landmarks=np.array(lms,np.float16),goal=np.array(goals),gsam=np.stack([gt,gs],axis=1).astype(np.float16))
    return name,n

if __name__=='__main__':
    es=json.load(open('/app/data/train/episodes.json'));sc=json.load(open('/app/data/train/scenes.json'))
    groups=[(s,[(i,e) for i,e in enumerate(es) if e['scene']==s],sc[s]) for s in sc]
    with ProcessPoolExecutor(12) as ex:
        for r in ex.map(process_scene,groups):print(r,flush=True)
