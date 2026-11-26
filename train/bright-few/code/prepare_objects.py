"""Index only the supplied training labels and our neural pseudo-labels."""
import json, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--pseudo',default='/app/cache/pseudo_v2.npy')
p.add_argument('--out',default='/app/cache/objects_v2');p.add_argument('--confidence',type=float,default=.72)
p.add_argument('--foreground-confidence',type=float,default=0.);a=p.parse_args()
cv2.setNumThreads(0);root=Path(a.out);root.mkdir(exist_ok=True,parents=True)
q=np.load(a.pseudo,mmap_mode='r');names=json.load(open('/app/cache/names.json'))

def make_item(index):
 if index<0:
  i=-index-1;path=sorted(Path('/app/data/train/labels').glob('*.tif'))[i]
  name=path.stem;y=np.asarray(Image.open(path));prob=np.eye(4,dtype='float32')[y]
  # Preserve adjacent buildings of different damage grades in labelled data.
  cc=np.zeros_like(y,dtype='int32');n=1
  for grade in (1,2,3):
   count,labels=cv2.connectedComponents((y==grade).astype('uint8'),8)
   use=labels>0;cc[use]=labels[use]+n-1;n+=count-1
 else:
  i=index;name=names[i];prob=q[i].astype('float32')/255
  y=prob.argmax(-1);n,cc=cv2.connectedComponents((y>0).astype('uint8'),8)
 area=np.bincount(cc.ravel(),minlength=n)
 sums=np.stack([np.bincount(cc.ravel(),weights=prob[:,:,c].ravel(),minlength=n) for c in (1,2,3)],1)
 cond=sums/sums.sum(1,keepdims=True).clip(1e-5)
 # Bounds without rescanning the image once for every object.
 ys,xs=np.indices(cc.shape);left=np.full(n,1024);top=left.copy();right=np.zeros(n,dtype='int32');bottom=right.copy()
 np.minimum.at(left,cc.ravel(),xs.ravel());np.maximum.at(right,cc.ravel(),xs.ravel())
 np.minimum.at(top,cc.ravel(),ys.ravel());np.maximum.at(bottom,cc.ravel(),ys.ravel())
 keep=(area>=64)&(area<40000)&((cond.max(1)>a.confidence) if index>=0 else True);keep[0]=False
 if index>=0 and a.foreground_confidence:
  background=np.bincount(cc.ravel(),weights=prob[:,:,0].ravel(),minlength=n)/area.clip(1)
  keep&=(1-background)>a.foreground_confidence
 records=[];output=np.zeros_like(y,dtype='uint16')
 lookup=np.zeros(n,dtype='uint16')
 for k,j in enumerate(np.flatnonzero(keep),1):
  lookup[j]=k
  records.append([index,k,int(left[j]),int(top[j]),int(right[j]-left[j]+1),int(bottom[j]-top[j]+1),int(area[j]),*cond[j].tolist()])
 output=lookup[cc]
 cv2.imwrite(str(root/f'{index}.png'),output)
 return records

all_records=[]
with ThreadPoolExecutor(16) as pool:
 for i,records in enumerate(pool.map(make_item,list(range(-14,0))+list(range(len(names))))):
  all_records.extend(records)
  if (i+1)%200==0:print(i+1,len(all_records),flush=True)
np.save(root/'records.npy',np.asarray(all_records,dtype='float32'))
print('complete',len(all_records),flush=True)
