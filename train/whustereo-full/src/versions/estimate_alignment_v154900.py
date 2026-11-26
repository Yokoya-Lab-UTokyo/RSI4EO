"""Estimate global image/LiDAR offsets from PROVIDED training labels.
Writes training metadata only; original labels are never changed.
"""
import os,json,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,tifffile
cv2.setNumThreads(1)

def one(path):
    name=path.stem
    l=tifffile.imread('/app/data/train/inputs/left/'+name+'.tif').astype(np.float32)
    r=tifffile.imread('/app/data/train/inputs/right/'+name+'.tif').astype(np.float32)
    gt=tifffile.imread(path).astype(np.float32)
    for im in (l,r):
        mean=cv2.GaussianBlur(im,(0,0),5);dev=im-mean
        std=np.sqrt(cv2.GaussianBlur(dev*dev,(0,0),5));im[:]=dev/np.maximum(std,10)
    yy,xx=np.mgrid[16:1008:4,16:1008:4].astype(np.float32)
    g=gt[16:1008:4,16:1008:4];a=l[16:1008:4,16:1008:4]
    valid=(g>=-128)&(g<64)&(xx-g>40)&(xx-g<984)
    costs=[]
    for d in range(-32,33):
        rr=cv2.remap(r,xx-g-d,yy,cv2.INTER_LINEAR)
        costs.append(float(np.minimum(np.abs(a-rr),2)[valid].mean()))
    j=int(np.argmin(costs));offset=j-32
    if 0<j<64:
        denom=costs[j-1]+costs[j+1]-2*costs[j]
        offset+=float(np.clip(.5*(costs[j-1]-costs[j+1])/max(denom,1e-8),-.5,.5))
    return name,dict(offset=offset,cost=costs[j],contrast=(float(np.median(costs))-costs[j]),endpoint=j in [0,64])

def main():
    files=sorted(Path('/app/data/train/labels').glob('*.tif'));start=time.time()
    results=dict(ThreadPoolExecutor(16).map(one,files));json.dump(results,open('training_alignment.json','w'),indent=2)
    vals=np.array([x['offset'] for x in results.values()]);print('offset quantiles',np.percentile(vals,[0,1,10,50,90,99,100]),'seconds',time.time()-start,flush=True)
    print('endpoints',sum(x['endpoint'] for x in results.values()),flush=True)
if __name__=='__main__':main()
