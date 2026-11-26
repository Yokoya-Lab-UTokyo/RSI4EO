import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('folder');args=ap.parse_args()
ps=sorted(Path(args.folder).glob('*.png'))
def count(p):
    with Image.open(p) as im: return np.bincount(np.asarray(im).ravel(),minlength=9)
with ThreadPoolExecutor(16) as ex: counts=np.stack(list(ex.map(count,ps)))
temporary=Path(args.folder)/'class_counts.tmp.npz'
np.savez(temporary,names=np.array([p.name for p in ps]),counts=counts)
os.replace(temporary,Path(args.folder)/'class_counts.npz')
print('tiles',len(ps),'fractions',counts.sum(0)/counts.sum(),flush=True)
