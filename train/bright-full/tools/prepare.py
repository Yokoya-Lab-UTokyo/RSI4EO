"""Create a training-only uint8 cache and deterministic within-event holdout."""
import os, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from PIL import Image

root=Path('/app/data/train'); out=Path('/app/cache/bright'); out.mkdir(parents=True,exist_ok=True)
names=sorted(p.stem for p in (root/'pre').glob('*.tif'))
events=sorted(set(n.rsplit('_',1)[0] for n in names))

def prepare(n):
    arrays=[np.array(Image.open(root/d/(n+'.tif'))) for d in ['pre','post','labels']]
    a,b,y=arrays
    z=np.concatenate([a,b[...,None],y[...,None]],axis=-1)
    np.save(out/(n+'.npy'),z)
    counts=np.bincount(y.ravel(),minlength=4).tolist()
    coords={}
    rng=np.random.default_rng(1729)
    for c in range(1,4):
        yy,xx=np.where(y[::4,::4]==c)
        if len(yy)>1024:
            ix=rng.choice(len(yy),1024,replace=False); yy=yy[ix]; xx=xx[ix]
        coords[str(c)]=np.stack([yy*4,xx*4],axis=1).tolist()
    return {'name':n,'event':events.index(n.rsplit('_',1)[0]),'counts':counts,'coords':coords}
with ThreadPoolExecutor(24) as pool:
    rows=list(pool.map(prepare,names))
val=set()
for e in events:
    group=[r for r in rows if r['name'].rsplit('_',1)[0]==e]
    group.sort(key=lambda r:hashlib.sha1(('bright-holdout-2026'+r['name']).encode()).hexdigest())
    val.update(r['name'] for r in group[:max(3,round(len(group)*.05))])
for r in rows:r['val']=r['name'] in val
meta={'events':events,'samples':rows}
Path('/app/methods/main/train_meta.json').write_text(json.dumps(meta))
print('prepared',len(rows),'validation',len(val),flush=True)
for i,e in enumerate(events):
    cnt=np.sum([r['counts'] for r in rows if r['event']==i],axis=0)
    print(e,cnt.tolist(),(cnt/cnt.sum()).round(5).tolist(),flush=True)
