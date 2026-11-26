"""Training-only connected building regions for an optional neural ROI classifier."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
cv2.setNumThreads(0)
rows=json.load(open('train_meta_geo.json'))['samples'];out=Path('/app/cache/objects');out.mkdir(exist_ok=True)
def process(item):
 i,r=item;a=np.load('/app/cache/bright/'+r['name']+'.npy',mmap_mode='r');y=np.array(a[:,:,4])
 n,cc,stats,_=cv2.connectedComponentsWithStats((y>0).astype(np.uint8),8)
 if n<=1:return np.zeros((0,10),dtype=np.int32)
 counts=np.bincount((cc.astype(np.int64)*4+y).ravel(),minlength=n*4).reshape(n,4)
 ids=np.flatnonzero((stats[:,4]>=24)&(stats[:,4]<=150000));ids=ids[ids>0]
 if not len(ids):return np.zeros((0,10),dtype=np.int32)
 np.save(out/(r['name']+'.npy'),cc.astype(np.uint16 if n<65536 else np.uint32))
 return np.column_stack([np.full(len(ids),i),ids,stats[ids,:4],counts[ids,1:4],stats[ids,4]]).astype(np.int32)
with ThreadPoolExecutor(20) as pool:objects=np.concatenate(list(pool.map(process,enumerate(rows))))
np.save(out/'metadata.npy',objects)
major=objects[:,6:9].argmax(1)
print('Objects',len(objects),'dominant classes',np.bincount(major,minlength=3).tolist(),flush=True)
val=np.array([rows[i]['val'] for i in objects[:,0]])
print('Train',int((~val).sum()),'holdout',int(val.sum()),'mixed',int((objects[:,6:9].max(1)<objects[:,9]*.9).sum()),flush=True)
