import os,json,time,argparse,numpy as np,torch
from pathlib import Path
from torch.utils.data import DataLoader
from cache_dino import Data
from networks import PixelMultiDino2
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=4);args=ap.parse_args();torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=True
 out=Path(os.environ.get('PASTIS_CACHE','/app/cache')+'/dinomulti2');out.mkdir(exist_ok=True)
 ids=sorted(json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json')))[args.rank::args.world];ids=[i for i in ids if not (out/(i+'.npy')).exists()]
 dl=DataLoader(Data(ids),batch_size=1,num_workers=3,pin_memory=True);model=PixelMultiDino2(indices=True).cuda().eval();start=time.monotonic()
 for j,(pids,x) in enumerate(dl):
  with torch.autocast('cuda',dtype=torch.bfloat16):f=model.extract(x.cuda()).half().cpu().numpy()
  for pid,ff in zip(pids,f):
   tmp=out/(pid+'.tmp')
   with tmp.open('wb') as fp:np.save(fp,ff)
   os.replace(tmp,out/(pid+'.npy'))
  if (j+1)%50==0:print(j+1,len(ids),time.monotonic()-start,flush=True)
 print('FINISHED',flush=True)
if __name__=='__main__':main()
