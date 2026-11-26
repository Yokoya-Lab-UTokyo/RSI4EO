"""Prepare a fast cache from only the supplied labelled training tiles."""
import json, os, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, rasterio
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)
cv2.setNumThreads(0)
root=Path('/app/data/train'); out=Path(os.environ['CANOPY_CACHE']);out.mkdir(exist_ok=True)
ids=sorted(p.stem for p in (root/'heights').glob('*.png'))
images=np.lib.format.open_memmap(out/'images.npy',mode='w+',dtype=np.uint8,shape=(len(ids),4,667,667))
heights=np.lib.format.open_memmap(out/'heights.npy',mode='w+',dtype=np.uint16,shape=(len(ids),667,667))
masks=np.lib.format.open_memmap(out/'masks.npy',mode='w+',dtype=np.uint8,shape=(len(ids),667,667))
def process(a):
 i,t=a
 with rasterio.open(root/'images'/f'{t}.tif') as f: images[i]=f.read()
 heights[i]=cv2.imread(str(root/'heights'/f'{t}.png'),-1)
 masks[i]=cv2.imread(str(root/'masks'/f'{t}.png'),-1)
with ThreadPoolExecutor(16) as ex: list(ex.map(process,enumerate(ids)))
images.flush();heights.flush();masks.flush()
(out/'ids.json').write_text(json.dumps(ids))
stats=json.loads(Path('analysis/tile_stats.json').read_text())
ranked=sorted(stats,key=lambda a:a[2])
rng=np.random.default_rng(2026);valid=[]
for j in range(10): valid.extend(rng.choice([a[0] for a in ranked[j*100:(j+1)*100]],10,replace=False).tolist())
split={'train':[i for i in ids if i not in valid],'val':sorted(valid)}
Path('split.json').write_text(json.dumps(split,indent=2))
print('Cached',len(ids),'labels; split',len(split['train']),len(split['val']))
