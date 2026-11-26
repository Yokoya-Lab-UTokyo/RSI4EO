import os,argparse,time,random,json,math
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from transformers import Sam2Model
BASE=Path(__file__).resolve().parent
SAM='/opt/checkpoints/hf/sam2.1-hiera-large'
cv2.setNumThreads(0);torch.set_num_threads(8)
class SamData(Dataset):
 def __init__(self,split='train',augment=True,all_data=False):
  self.rows=[];self.augment=augment;self.cats=json.load(open(BASE/'artifacts/categories.json'))
  for r in json.load(open(BASE/'artifacts/query_records.json')):
   if r['split']!=split and not all_data:continue
   for k,t in enumerate(r['targets'],1):self.rows.append({'image':r['image'],'label':f"{r['id']}_{k}.png",**t})
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];im=cv2.imread('/app/data/train/images/'+r['image'])[:,:,::-1].copy();mask=cv2.imread('/app/data/train/labels/'+r['label'],0)>0
  h,w=mask.shape;boxes=np.array(r['boxes'],np.float32)
  if len(boxes)>1 and (random.random()<.8 if self.augment else True):
   box=boxes[random.randrange(len(boxes))] if self.augment else boxes[0]
   x1,y1,x2,y2=box;region=np.zeros_like(mask);region[max(0,int(y1)):min(h,int(y2)+1),max(0,int(x1)):min(w,int(x2)+1)]=True;mask&=region
  else:box=np.array([boxes[:,0].min(),boxes[:,1].min(),boxes[:,2].max(),boxes[:,3].max()])
  box=box*np.array([1024/w,1024/h,1024/w,1024/h]);im=cv2.resize(im,(1024,1024),interpolation=cv2.INTER_LINEAR);mask=cv2.resize(mask.astype(np.float32),(512,512),interpolation=cv2.INTER_NEAREST)
  if self.augment:
   if random.random()<.5:
    im=im[:,::-1];mask=mask[:,::-1];box[[0,2]]=1024-box[[2,0]]
   if random.random()<.5:
    im=im[::-1];mask=mask[::-1];box[[1,3]]=1024-box[[3,1]]
   if random.random()<.5:
    im=im.transpose(1,0,2);mask=mask.T;box=box[[1,0,3,2]]
   d=np.array([max(2,(box[2]-box[0])*.1),max(2,(box[3]-box[1])*.1)]*2)
   box+=np.random.uniform(-1,1,4)*d;box=np.clip(box,0,1024)
   if random.random()<.5:im=np.clip(im.astype(np.float32)*random.uniform(.85,1.15)+random.uniform(-10,10),0,255)
  return torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float()/255,torch.tensor(box,dtype=torch.float32),torch.tensor(self.cats.index(r['category'])),torch.from_numpy(np.ascontiguousarray(mask))
class CategorySAM(torch.nn.Module):
 def __init__(self):
  super().__init__();self.sam=Sam2Model.from_pretrained(SAM);self.category_embedding=torch.nn.Embedding(122,256);torch.nn.init.zeros_(self.category_embedding.weight)
  for p in self.sam.parameters():p.requires_grad_(False)
  for name in ['mask_decoder','prompt_encoder']:
   for p in getattr(self.sam,name).parameters():p.requires_grad_(True)
  self.sam.mask_decoder.dynamic_multimask_via_stability=False
  self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
 def train(self,mode=True):
  super().train(mode);self.sam.vision_encoder.eval();return self
 def forward(self,x,boxes,cats):
  with torch.no_grad():emb=self.sam.get_image_embeddings((x-self.mean)/self.std)
  return self.sam(image_embeddings=emb,input_boxes=boxes[:,None],target_embedding=self.category_embedding(cats)[:,None,None,:],multimask_output=False).pred_masks[:,0,0]
 def train_state(self):
  return {k:v.detach().cpu() for k,v in self.state_dict().items() if k.startswith(('sam.mask_decoder.','sam.prompt_encoder.','category_embedding.'))}
@torch.no_grad()
def validate(model,loader):
 model.eval();vals=[]
 for x,box,c,m in loader:
  x,box,c,m=[v.cuda(non_blocking=True) for v in [x,box,c,m]]
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x,box,c)
  pred=F.interpolate(pred[:,None].float(),m.shape[-2:],mode='bilinear',align_corners=False)[:,0]>0
  inter=(pred&(m>0)).sum((1,2));union=(pred|(m>0)).sum((1,2));vals.extend(((inter+1e-6)/(union+1e-6)).cpu().tolist())
 model.train();return float(np.mean(vals))
def main():
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=8);p.add_argument('--epochs',type=int,default=5);p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--name',default='sam_v1');p.add_argument('--steps',type=int,default=0);p.add_argument('--resume');p.add_argument('--all-data',action='store_true');p.add_argument('--max-hours',type=float,default=3.6);a=p.parse_args()
 random.seed(167);np.random.seed(167);torch.manual_seed(167)
 ds=SamData(all_data=a.all_data);val=SamData('val',False);counts=Counter(r['category'] for r in ds.rows);weights=np.array([1/math.sqrt(counts[r['category']]) for r in ds.rows]);weights=.5/len(weights)+.5*weights/weights.sum()
 dl=DataLoader(ds,batch_size=a.batch,sampler=WeightedRandomSampler(weights,len(ds),True),num_workers=8,pin_memory=True,persistent_workers=True)
 vl=DataLoader(val,batch_size=a.batch,num_workers=4,pin_memory=True)
 model=CategorySAM().cuda()
 if a.resume:model.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'],strict=False)
 opt=torch.optim.AdamW([{'params':[p for p in model.sam.parameters() if p.requires_grad],'lr':a.lr},{'params':model.category_embedding.parameters(),'lr':a.lr*10}],weight_decay=.01)
 start=time.time();step=0;best=0;total=len(dl)*a.epochs;losses=[];model.train()
 for ep in range(a.epochs):
  for x,box,c,m in dl:
   x,box,c,m=[v.cuda(non_blocking=True) for v in [x,box,c,m]]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    out=model(x,box,c);out=F.interpolate(out[:,None].float(),m.shape[-2:],mode='bilinear',align_corners=False)[:,0]
    bce=F.binary_cross_entropy_with_logits(out,m,reduction='none').mean((1,2));prob=out.sigmoid();dice=1-(2*(prob*m).sum((1,2))+1)/(prob.sum((1,2))+m.sum((1,2))+1);loss=(bce+dice).mean()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step();step+=1
   mult=min(1,step/100)*(.1+.9*.5*(1+math.cos(math.pi*step/total)))
   for group,lr in zip(opt.param_groups,[a.lr,a.lr*10]):group['lr']=lr*mult
   losses.append(loss.item())
   if step%50==0 or step==1:print(json.dumps({'epoch':ep+1,'step':step,'loss':round(np.mean(losses[-50:]),4),'seconds_per_step':round((time.time()-start)/step,3),'hours':round((time.time()-start)/3600,3),'mem_GB':round(torch.cuda.max_memory_allocated()/1e9,1)}),flush=True)
   if step%1000==0:
    dest=BASE/'artifacts'/f'{a.name}_progress.pt';torch.save({'model':model.train_state(),'step':step,'args':vars(a)},str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
   if a.steps and step>=a.steps:break
   if time.time()-start>a.max_hours*3600:break
  score=validate(model,vl);print('VALIDATION',ep+1,score,flush=True)
  state={'model':model.train_state(),'epoch':ep+1,'giou':score,'args':vars(a)}
  dest=BASE/'artifacts'/f'{a.name}_last.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
  if score>best:
   best=score;dest=BASE/'artifacts'/f'{a.name}_best.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
  if a.steps and step>=a.steps:break
  if time.time()-start>a.max_hours*3600:break
if __name__=='__main__':main()
