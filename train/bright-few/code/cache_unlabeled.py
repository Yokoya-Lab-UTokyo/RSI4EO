import json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from advanced_data import read_sample

root=Path('/app/data/unlabeled');dest=Path('/app/cache');dest.mkdir(exist_ok=True)
names=sorted(p.stem for p in (root/'pre').glob('*.tif'))
arr=np.lib.format.open_memmap(dest/'unlabeled.npy',mode='w+',dtype=np.uint8,shape=(len(names),1024,1024,4))
t=time.time()
def load(item):
 i,name=item
 arr[i]=read_sample(root,name,False)[0]
 return i
with ThreadPoolExecutor(16) as pool:
 for j,i in enumerate(pool.map(load,enumerate(names))):
  if (j+1)%250==0:print(j+1,time.time()-t,flush=True)
arr.flush()
json.dump(names,open(dest/'names.json','w'))
print('complete',time.time()-t,flush=True)
