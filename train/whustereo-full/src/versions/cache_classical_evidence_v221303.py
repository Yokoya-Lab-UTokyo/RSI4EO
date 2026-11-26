"""Build auxiliary evidence for provided images, never alter supplied labels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,cv2,numpy as np,tifffile
from classical_evidence import classical_disparity
cv2.setNumThreads(1);root=Path('/app/data/train/inputs');files=sorted((root/'left').glob('*.tif'));out=Path('/app/classical_cache');out.mkdir(exist_ok=True);start=time.time()
def one(path):
 images=[]
 for side in ['left','right']:
  x=tifffile.imread(root/side/path.name).astype(np.float32);images.append(np.clip((x-x.mean())/max(x.std(),1e-6),-6,6))
 p=classical_disparity(*images);tifffile.imwrite(out/path.name,p)
for j,_ in enumerate(ThreadPoolExecutor(12).map(one,files)):
 if (j+1)%200==0:print(j+1,len(files),round(time.time()-start,1),flush=True)
print('CLASSICAL EVIDENCE READY',len(files),round(time.time()-start,1),flush=True)
