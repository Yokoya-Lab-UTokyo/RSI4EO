import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import glob
import numpy as np
import torch
from model import SpatialPrior

torch.set_num_threads(4)
text=np.zeros((22001,4096),np.float32)
for path in glob.glob('/app/cache/text_*.npz'):
    z=np.load(path);text[z['ids']]=z['features']
m=SpatialPrior().cuda().eval();m.load_state_dict(torch.load('artifacts/prior_disjoint.pt',weights_only=False)['state_dict'])
for path in sorted(glob.glob('/app/cache/geometry_*.npz')):
    z=np.load(path);b=z['base'];l=z['landmarks'];t=text[z['ids']];out=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(t),64):
            o=m(torch.from_numpy(b[i:i+64]).float().cuda(),torch.from_numpy(l[i:i+64]).float().cuda(),torch.from_numpy(t[i:i+64]).cuda())
            out.append(o.float().cpu().numpy().astype(np.float16))
    np.save(path.replace('geometry_','prior_').replace('.npz','.npy'),np.concatenate(out))
    print(path,flush=True)
