# Stage neural8 of tools/stages.py.
# PSEUDO_COUNT: expected number of label files (default 1455; smaller in the smoke test).
from pathlib import Path
import os
import numpy as np
out=Path('/app/pseudo/neural8');out.mkdir(exist_ok=True)
base=Path('/app/pseudo/neural7');large=Path('/app/pseudo/large6')
assert len(list(large.glob('*.npy')))==int(os.environ.get('PSEUDO_COUNT','1455'))
for p in large.glob('*.npy'):
    q=.5*np.load(p).astype(np.float32)+.5*np.load(base/p.name).astype(np.float32)
    q/=q.sum(0,keepdims=True)
    np.save(out/p.name,q.astype(np.float16))
print('Prepared 1,455 balanced ensemble/transformer pseudo-labels.')
