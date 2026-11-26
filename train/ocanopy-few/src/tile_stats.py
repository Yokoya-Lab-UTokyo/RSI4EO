"""Per-tile statistics of the labelled training tiles (analysis/tile_stats.json, relative to the
working directory). prepare_data.py ranks tiles by their mean valid height (column 2) to draw a
height-stratified 100-tile holdout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2, rasterio, warnings, json
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)
ids=sorted(p.stem for p in Path('/app/data/train/heights').glob('*.png'))
def one(i):
 y=cv2.imread('/app/data/train/heights/'+i+'.png',-1)/10
 m=cv2.imread('/app/data/train/masks/'+i+'.png',-1)>0
 with rasterio.open('/app/data/train/images/'+i+'.tif') as f: x=f.read()[:,::8,::8].astype(float)
 return i, m.mean(), y[m].mean() if m.any() else 0, np.histogram(y[m],bins=[0,2,5,10,15,20,30,60])[0].tolist(), x.mean((1,2)).tolist(),x.std((1,2)).tolist()
with ThreadPoolExecutor(16) as ex: r=list(ex.map(one,ids))
Path('analysis').mkdir(exist_ok=True)
Path('analysis/tile_stats.json').write_text(json.dumps(r))
print('tile statistics for',len(r),'labelled tiles',flush=True)
