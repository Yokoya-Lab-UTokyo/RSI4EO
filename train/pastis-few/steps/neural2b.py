# Stage neural2b of tools/stages.py.
# The per-class scale is a fixed constant (19 values).
import json,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
scale=np.array([0.4892203444691864, 0.57905409244752, 0.7875036526413618, 0.7994198414379088, 1.3431916184364514, 1.4357499979619877, 3.7473305742470977, 1.982252403392739, 1.7157906100396305, 1.7597115210443628, 1.9197652089670179, 1.9032917709965682, 2.788757646822095, 3.687621026937554, 1.2882154510890662, 1.6164006231428882, 2.3061952390937015, 3.281410178989355, 3.3657528343702894],np.float32)[:,None,None]
out=Path('/app/pseudo/neural2b');out.mkdir(exist_ok=True)
def one(p):
 z=np.load(p).astype(np.float32)*scale;z/=z.sum(0,keepdims=True);np.save(out/p.name,z.astype(np.float16))
with ThreadPoolExecutor(12) as pool:list(pool.map(one,Path('/app/pseudo/neural2').glob('*.npy')))
