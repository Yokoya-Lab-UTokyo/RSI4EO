import json, hashlib, random, os
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
ROOT=Path('/app/data/train'); OUT=Path('/app/methods/main/artifacts')
q=json.load(open(ROOT/'queries.json')); ann=json.load(open(ROOT/'annotations.json'))
categories=sorted(set(t['category'] for a in ann.values() for t in a['targets']))
json.dump(categories,open(OUT/'categories.json','w'),indent=2)
images=sorted(set(x['image'] for x in q))
def digest(name):
 im=cv2.imread(str(ROOT/'images'/name)); return name, hashlib.sha256(im.tobytes()).hexdigest(), im.shape[:2]
with ThreadPoolExecutor(24) as pool: hashes=list(pool.map(digest,images))
meta={n:{'hash':h,'size':sz} for n,h,sz in hashes}
groups=defaultdict(list)
for n,h,_ in hashes:groups[h].append(n)
rng=random.Random(471); keys=sorted(groups);rng.shuffle(keys)
val_hashes=set(keys[:500]); by_image=defaultdict(list)
for row in q:
 item={**row,**ann[row['id']], 'size':meta[row['image']]['size']}
 item['split']='val' if meta[row['image']]['hash'] in val_hashes else 'train'
 by_image[meta[row['image']]['hash']].append(item)
records=[]
for h,rows in by_image.items():
 targets=defaultdict(list)
 for row in rows:
  for k,t in enumerate(row['targets'],1): targets[t['category']].append(f"{row['id']}_{k}.png")
 records.append({'image':rows[0]['image'],'targets':dict(targets),'split':rows[0]['split']})
json.dump(records,open(OUT/'seg_records.json','w'))
rows=[r for rs in by_image.values() for r in rs]
json.dump(rows,open(OUT/'query_records.json','w'))
json.dump([r['id'] for r in rows if r['split']=='val'],open(OUT/'val_ids.json','w'))
print('unique images',len(images),'pixel unique',len(groups),'seg train',sum(r['split']=='train' for r in records),'val queries',sum(r['split']=='val' for r in rows),flush=True)
