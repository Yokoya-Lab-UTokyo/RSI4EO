from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from utae import prepare_raw

def one(p):
    out=Path('/app/cache/raw')/(p.stem[3:]+'.npy')
    if not out.exists():np.save(out,prepare_raw(np.load(p)))

if __name__=='__main__':
    Path('/app/cache/raw').mkdir(parents=True,exist_ok=True)
    paths=sorted(Path('/app/data/train/inputs').glob('S2_*.npy'))
    with ProcessPoolExecutor(16) as pool:
        for i,_ in enumerate(pool.map(one,paths),1):
            if i%100==0:print('raw',i,flush=True)
