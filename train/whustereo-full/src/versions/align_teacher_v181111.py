import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,tifffile
ap=argparse.ArgumentParser();ap.add_argument('--reference',required=True);ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);files=sorted(Path(args.source).glob('*.tif'))
def one(p):
 a=tifffile.imread(Path(args.reference)/p.name).astype(np.float32);b=tifffile.imread(p).astype(np.float32);shift=float(np.median(a-b));tifffile.imwrite(out/p.name,b+shift);return p.stem,shift
biases=dict(ThreadPoolExecutor(12).map(one,files));json.dump(biases,open(out/'biases.json','w'));print('aligned',len(biases),'provided training pairs',flush=True)
