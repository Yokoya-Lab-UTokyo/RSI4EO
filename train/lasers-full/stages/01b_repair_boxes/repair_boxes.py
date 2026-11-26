"""Repair the derived training boxes in artifacts/query_records.json.

Keeps only boxes that are four numbers; a target left without any box gets the bounding box of its
label mask (or [0, 0, 1, 1] for an empty mask). In the LaSeRS training split this affects one
target, whose box list is [None].
"""
import json,cv2,numpy as np
from pathlib import Path
p=Path('/app/methods/main/artifacts/query_records.json');rows=json.load(open(p));n=0
for r in rows:
 for k,t in enumerate(r['targets'],1):
  boxes=[b for b in (t['boxes'] or []) if isinstance(b,list) and len(b)==4 and all(isinstance(v,(int,float)) for v in b)]
  if len(boxes)!=len(t['boxes'] or []):n+=1
  if not boxes:
   m=cv2.imread(f"/app/data/train/labels/{r['id']}_{k}.png",0);yy,xx=np.where(m>0)
   boxes=[[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]] if len(xx) else [[0,0,1,1]]
  t['boxes']=boxes
json.dump(rows,open(p,'w'))
print('repaired derived training boxes',n)
