import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('dest');a=p.parse_args()
names=json.load(open('/app/cache/names.json'))
q=np.lib.format.open_memmap(a.dest,mode='w+',dtype=np.uint8,shape=(len(names),1024,1024,4))
t=time.time()
def load(z):
 i,n=z;q[i]=np.asarray(Image.open(Path(a.source)/f'{n}_probs.png'));return i
with ThreadPoolExecutor(16) as pool:
 for j,i in enumerate(pool.map(load,enumerate(names))):
  if (j+1)%500==0:print(j+1,time.time()-t,flush=True)
q.flush();print('complete',time.time()-t,flush=True)
