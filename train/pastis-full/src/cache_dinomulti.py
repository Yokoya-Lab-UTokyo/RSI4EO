import os
import json,time,numpy as np,torch
from pathlib import Path
from torch.utils.data import DataLoader
from cache_dino import Data
from networks import PixelMultiDino
@torch.inference_mode()
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 out=Path(os.environ.get('PASTIS_CACHE','/app/cache')+'/dinomulti');out.mkdir(exist_ok=True)
 ids=sorted(json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json')));ids=[i for i in ids if not (out/(i+'.npy')).exists()]
 dl=DataLoader(Data(ids),batch_size=1,num_workers=4,pin_memory=True)
 model=PixelMultiDino(indices=True).cuda().eval();start=time.monotonic()
 for j,(pids,x) in enumerate(dl):
  with torch.autocast('cuda',dtype=torch.bfloat16):f=model.extract(x.cuda()).half().cpu().numpy()
  for pid,ff in zip(pids,f):np.save(out/(pid+'.npy'),ff)
  if (j+1)%50==0:print(j+1,len(ids),time.monotonic()-start,flush=True)
 print('FINISHED',flush=True)
if __name__=='__main__':main()
