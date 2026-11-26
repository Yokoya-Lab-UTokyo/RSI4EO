"""Add projected corner coordinates of every training pair to the metadata and
write per-event coordinate statistics (geo_stats.json)."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json, numpy as np, rasterio
from pyproj import Transformer
files=sorted(Path('/app/data/train/pre').glob('*.tif'))
def read(p):
 with rasterio.open(p) as src:
  tr=Transformer.from_crs(src.crs,'EPSG:3857',always_xy=True)
  a=src.transform
  px,py=tr.transform(*a*(0,0)) if False else (0,0)
  coords=[]
  for xy in [(0,0),(src.width,0),(0,src.height),(src.width/2,src.height/2)]:
   x,y=a*xy;coords.append(tr.transform(x,y))
  return p.stem,coords,src.crs.to_string(),list(a)
with ThreadPoolExecutor(16) as ex:out=list(ex.map(read,files))
meta=json.load(open('/app/methods/main/train_meta.json'));lookup={n:c for n,c,_,_ in out}
stats={}
for e in meta['events']:
 c=np.array([c[3] for n,c,_,_ in out if n.rsplit('_',1)[0]==e])
 stats[e]={'mean':c.mean(0).tolist(),'scale':np.maximum(c.std(0),1000).tolist(),'min':c.min(0).tolist(),'max':c.max(0).tolist()}
 print(e,'span-km',((c.max(0)-c.min(0))/1000).round(2).tolist())
for r in meta['samples']:r['geo']=lookup[r['name']]
Path('/app/methods/main/train_meta_geo.json').write_text(json.dumps(meta))
Path('/app/methods/main/geo_stats.json').write_text(json.dumps(stats,indent=2))
