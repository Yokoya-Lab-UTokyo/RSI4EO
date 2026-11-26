# Stage neural7 of tools/stages.py.
import json
from pathlib import Path
import numpy as np
old=json.load(open('teacher6.json'))
scale=np.array(old['class_scale'],np.float32)[:,None,None]
out=Path('/app/pseudo/neural7');out.mkdir(exist_ok=True)
for p in sorted(Path('/app/pseudo/neural6').glob('*.npy')):
    a=np.load(p).astype(np.float32)/scale
    a/=a.sum(0,keepdims=True)
    np.save(out/p.name,a.astype(np.float16))
print('Recalibrated',len(list(out.glob('*.npy'))),'training pseudo-label files')
