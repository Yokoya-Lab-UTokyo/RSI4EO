import os,json,argparse,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,tifffile
from calibration import dino_stats,pair_stats

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pred',default='/app/calib_base');ap.add_argument('--out',default='/app/calibration_data.npz');args=ap.parse_args()
 ids=sorted(p.stem for p in Path('/app/data/train/labels').glob('*.tif'));cities=json.load(open('/app/data/train/cities.json'))
 def one(i):
  p=tifffile.imread(Path(args.pred)/(i+'.tif')).astype(np.float32)
  l=tifffile.imread('/app/data/train/inputs/left/'+i+'.tif').astype(np.float32);r=tifffile.imread('/app/data/train/inputs/right/'+i+'.tif').astype(np.float32)
  g=tifffile.imread('/app/data/train/labels/'+i+'.tif').astype(np.float32);ok=(g>=-128)&(g<64);res=g[ok]-p[ok]
  feat=np.load('/app/dino_cache/left/'+i+'.npy');x=np.concatenate([dino_stats(feat),pair_stats(p,l,r)])
  # Residual histogram is only used to measure local validation D1 for any predicted scalar.
  hist=np.histogram(res,np.arange(-64,64.0001,.05))[0].astype(np.int32)
  return x,np.median(res),ok.sum(),hist,sorted(set(cities.values())).index(cities[i])
 start=time.time();rows=list(ThreadPoolExecutor(12).map(one,ids))
 np.savez(args.out,ids=np.array(ids),x=np.stack([x[0] for x in rows]),y=np.array([x[1] for x in rows]),n=np.array([x[2] for x in rows]),hist=np.stack([x[3] for x in rows]),city=np.array([x[4] for x in rows]))
 print('prepared',len(ids),'shape',rows[0][0].shape,'seconds',time.time()-start,flush=True)
if __name__=='__main__':main()
