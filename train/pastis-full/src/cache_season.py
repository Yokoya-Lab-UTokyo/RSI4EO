import os,json,time,argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from temporal_data import composite,date_offsets,normalize

def work(task):
    pid,meta,bins,version=task;dest=Path(os.environ.get('PASTIS_CACHE','/app/cache'))/(f'season{bins}'+('v2' if version==2 else ''))/f'{pid}.npy'
    if not dest.exists():
        x=np.load(os.environ.get('PASTIS_TRAIN','/app/data/train')+f'/inputs/S2_{pid}.npy')
        x=normalize(composite(x,date_offsets(meta['dates']),bins,version))
        np.save(dest,x.astype(np.float16))
    return pid
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--bins',type=int,default=18);ap.add_argument('--version',type=int,default=1);args=ap.parse_args()
    (Path(os.environ.get('PASTIS_CACHE','/app/cache'))/(f'season{args.bins}'+('v2' if args.version==2 else ''))).mkdir(parents=True,exist_ok=True)
    m=json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json'));start=time.time()
    with ProcessPoolExecutor(24) as pool:
        for i,_ in enumerate(pool.map(work,[(i,v,args.bins,args.version) for i,v in m.items()])):
            if i%100==0:print(i,round(time.time()-start,1),flush=True)
