import os,json,argparse,time,random,math
from functools import lru_cache
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from crop_model import CropClassifier,FINE_CATEGORIES,object_crop
BASE=Path(__file__).resolve().parent
cv2.setNumThreads(0);torch.set_num_threads(6)

def prepare():
 aliases={}
 for r in json.load(open(BASE/'artifacts/seg_records.json')):
  for names in r['targets'].values():
   for name in names:aliases[name.rsplit('_',1)[0]]=r['image']
 negatives={'storage tank','tennis court','basketball court','baseball field','swimming pool','cooling tower','tree','windmill','chimney','building','helicopter'};records={};background={}
 for r in json.load(open(BASE/'artifacts/query_records.json')):
  im=aliases[r['id']]
  for t in r['targets']:
   cat=t['category']
   if cat not in FINE_CATEGORIES and cat not in negatives:continue
   label=FINE_CATEGORIES.index(cat) if cat in FINE_CATEGORIES else len(FINE_CATEGORIES)
   for box in t['boxes']:
    key=(im,label,*[round(v,1) for v in box]);entry={'image':im,'box':box,'category':cat,'label':label,'split':r['split']}
    (records if cat in FINE_CATEGORIES else background)[key]=entry
 bg=list(background.values());random.Random(547).shuffle(bg);records=list(records.values())+bg[:3000]
 json.dump(records,open(BASE/'artifacts/crop_records.json','w'));return records

@lru_cache(maxsize=8192)
def load_image(name):return cv2.imread('/app/data/train/images/'+name)[:,:,::-1].copy()

class Crops(Dataset):
 def __init__(self,rows,augment=True):self.rows=rows;self.augment=augment
 def __len__(self):return len(self.rows)
 def __getitem__(self,index):
  r=self.rows[index];rgb=load_image(r['image']);jitter=(random.uniform(-.12,.12),random.uniform(-.12,.12),random.uniform(.8,1.4)) if self.augment else None
  x=object_crop(rgb,r['box'],jitter=jitter)
  if self.augment:
   if random.random()<.5:x=x[:,::-1]
   if random.random()<.5:x=x[::-1]
   x=np.rot90(x,random.randrange(4))
   if random.random()<.7:x=np.clip(x.astype(np.float32)*random.uniform(.7,1.3)+random.uniform(-12,12),0,255)
   if random.random()<.1:x=cv2.GaussianBlur(x,(3,3),random.uniform(.2,.9))
  return torch.from_numpy(np.ascontiguousarray(x)).permute(2,0,1).float()/255,r['label']

@torch.inference_mode()
def validate(model,loader):
 model.eval();correct=np.zeros(len(FINE_CATEGORIES)+1);counts=correct.copy()
 for x,c in loader:
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x.cuda(non_blocking=True)).argmax(1).cpu()
  for y,z in zip(c.tolist(),pred.tolist()):counts[y]+=1;correct[y]+=int(y==z)
 model.train();return float(correct.sum()/counts.sum()),float(correct[:-1].sum()/counts[:-1].sum()),[(float(v/n) if n else 0,int(n)) for v,n in zip(correct,counts)]

def main():
 p=argparse.ArgumentParser();p.add_argument('--backbone',default='dinov3');p.add_argument('--name',default='crop_v1');p.add_argument('--epochs',type=int,default=40);p.add_argument('--batch',type=int,default=64);p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--head-lr',type=float,default=3e-4);p.add_argument('--encoder-init');p.add_argument('--resume');p.add_argument('--all-data',action='store_true');p.add_argument('--max-hours',type=float,default=3.5);a=p.parse_args()
 torch.manual_seed(87);random.seed(87);np.random.seed(87);rows=prepare();tr=[r for r in rows if a.all_data or r['split']=='train'];va=[r for r in rows if r['split']=='val'];counts=Counter(r['label'] for r in tr);weights=np.array([1/math.sqrt(counts[r['label']]) for r in tr]);weights=.5/len(tr)+.5*weights/weights.sum()
 dl=DataLoader(Crops(tr),batch_size=a.batch,sampler=WeightedRandomSampler(weights,len(tr),True),num_workers=8,pin_memory=True,persistent_workers=True);vl=DataLoader(Crops(va,False),batch_size=a.batch,num_workers=4,pin_memory=True,persistent_workers=True)
 model=CropClassifier(backbone=a.backbone).cuda()
 if a.encoder_init:
  st=torch.load(a.encoder_init,map_location='cpu',weights_only=False)['model'];model.encoder.load_state_dict({k[len('encoder.'):]:v for k,v in st.items() if k.startswith('encoder.')})
 if a.resume:model.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'])
 opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':a.lr},{'params':model.head.parameters(),'lr':a.head_lr}],weight_decay=.05);start=time.time();step=0;best=0;total=len(dl)*a.epochs;model.train()
 print('DATA',len(tr),len(va),dict(counts),flush=True)
 for ep in range(a.epochs):
  losses=[]
  for x,c in dl:
   x,c=x.cuda(non_blocking=True),c.cuda(non_blocking=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x);loss=F.cross_entropy(logits.float(),c,label_smoothing=.03)
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();step+=1;losses.append(loss.item());mult=min(1,step/100)*(.1+.9*.5*(1+math.cos(math.pi*step/total)))
   for g,lr in zip(opt.param_groups,[a.lr,a.head_lr]):g['lr']=lr*mult
   if step%100==0 or step==1:print(json.dumps({'epoch':ep+1,'step':step,'loss':float(np.mean(losses[-100:])),'hours':(time.time()-start)/3600,'memory_GB':torch.cuda.max_memory_allocated()/1e9}),flush=True)
   if time.time()-start>a.max_hours*3600:break
  acc,fine,stats=validate(model,vl);print('VALIDATION',ep+1,acc,fine,flush=True);state={'model':model.state_dict(),'args':vars(a),'epoch':ep+1,'accuracy':acc,'fine_accuracy':fine,'classes':stats,'categories':FINE_CATEGORIES}
  path=BASE/'artifacts'/f'{a.name}_last.pt';torch.save(state,str(path)+'.tmp');os.replace(str(path)+'.tmp',path)
  if fine>best:
   best=fine;path=BASE/'artifacts'/f'{a.name}_best.pt';torch.save(state,str(path)+'.tmp');os.replace(str(path)+'.tmp',path)
  if time.time()-start>a.max_hours*3600:break
if __name__=='__main__':main()
