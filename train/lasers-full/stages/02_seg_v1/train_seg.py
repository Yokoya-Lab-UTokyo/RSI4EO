import argparse, os, json, time, random, math
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,DistributedSampler,WeightedRandomSampler
from seg_model import Segmenter
cv2.setNumThreads(0);torch.set_num_threads(8)
BASE=Path(__file__).resolve().parent
class SegData(Dataset):
 def __init__(self,split,size,augment=True):
  self.rows=[r for r in json.load(open(BASE/'artifacts/seg_records.json')) if r['split']==split]
  self.cats=json.load(open(BASE/'artifacts/categories.json'));self.size=size;self.augment=augment
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];s=self.size
  im=cv2.imread('/app/data/train/images/'+r['image'])[:,:,::-1].copy()
  im=cv2.resize(im,(s,s),interpolation=cv2.INTER_LINEAR)
  masks=[];classes=[]
  for cat,names in r['targets'].items():
   mask=np.zeros((s,s),np.uint8)
   for name in names:
    m=cv2.imread('/app/data/train/labels/'+name,0)
    m=cv2.resize(m,(s,s),interpolation=cv2.INTER_NEAREST)
    mask|=(m>0).astype(np.uint8)
   masks.append(mask);classes.append(self.cats.index(cat))
  masks=np.stack(masks)
  if self.augment:
   if random.random()<.5:im=im[:,::-1];masks=masks[:,:,::-1]
   if random.random()<.5:im=im[::-1];masks=masks[:,::-1,:]
   k=random.randrange(4);im=np.rot90(im,k);masks=np.rot90(masks,k,axes=(1,2))
   if random.random()<.8:
    im=np.clip(im.astype(np.float32)*random.uniform(.8,1.2)+random.uniform(-15,15),0,255)
   if random.random()<.2:
    gray=im.mean(2,keepdims=True); alpha=random.uniform(.2,.8);im=im*alpha+gray*(1-alpha)
  return torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float()/255,torch.tensor(classes),torch.from_numpy(np.ascontiguousarray(masks)).float()
def collate(batch):
 ims,cs,ms=zip(*batch)
 bi=torch.cat([torch.full((len(c),),i,dtype=torch.long) for i,c in enumerate(cs)])
 return torch.stack(ims),bi,torch.cat(cs),torch.cat(ms)
@torch.no_grad()
def validate(model,loader,device):
 model.eval();stats=torch.zeros(4,device=device);cats=torch.zeros(122,2,device=device)
 for x,bi,ci,m in loader:
  x,bi,ci,m=[v.to(device,non_blocking=True) for v in [x,bi,ci,m]]
  with torch.autocast('cuda',dtype=torch.bfloat16):o=model(x)[bi,ci]
  o=F.interpolate(o[:,None].float(),size=m.shape[-2:],mode='bilinear',align_corners=False)[:,0]>0
  m=m>0;inter=(o&m).sum((1,2));union=(o|m).sum((1,2));iou=(inter+1e-6)/(union+1e-6)
  stats+=torch.stack([iou.sum(),torch.tensor(len(iou),device=device),inter.sum(),union.sum()])
  cats[:,0].scatter_add_(0,ci,iou);cats[:,1].scatter_add_(0,ci,torch.ones_like(iou))
 if dist.is_initialized():dist.all_reduce(stats);dist.all_reduce(cats)
 model.train();return (stats[0]/stats[1]).item(),(stats[2]/stats[3]).item(),cats.cpu().tolist()
def main():
 p=argparse.ArgumentParser();p.add_argument('--size',type=int,default=640);p.add_argument('--batch',type=int,default=6);p.add_argument('--epochs',type=int,default=16);p.add_argument('--workers',type=int,default=8);p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--head-lr',type=float,default=3e-4);p.add_argument('--resume');p.add_argument('--name',default='seg_v1');p.add_argument('--max-hours',type=float,default=3.7);p.add_argument('--all-data',action='store_true');p.add_argument('--steps',type=int,default=0);p.add_argument('--emulate-world',type=int,default=1);a=p.parse_args()
 rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local);device=torch.device('cuda',local)
 if world>1:dist.init_process_group('nccl')
 random.seed(42+rank);np.random.seed(42+rank);torch.manual_seed(42+rank)
 train=SegData('train',a.size);val=SegData('val',a.size,False)
 if a.all_data:train.rows+=val.rows
 # Half uniform, half rare-category oversampling.
 counts=Counter(c for r in train.rows for c in r['targets'])
 weights=np.array([max(1/math.sqrt(counts[c]) for c in r['targets']) for r in train.rows]);weights=.5/len(weights)+.5*weights/weights.sum()
 # --emulate-world W (single GPU): draw the ids of W data-parallel ranks exactly as a W-process run
 # does and yield, for every optimizer step, the W per-rank batches one after another.
 ew=a.emulate_world;assert world==1 or ew==1
 per_rank=math.ceil(len(train)/(world*ew))
 class BalancedSampler(torch.utils.data.Sampler):
  def __init__(self):self.epoch=0
  def __len__(self):return per_rank if ew==1 else per_rank//a.batch*ew
  def __iter__(self):
   g=torch.Generator().manual_seed(999+self.epoch)
   ids=torch.multinomial(torch.tensor(weights),per_rank*world*ew,True,generator=g).tolist()
   if ew==1:return iter(ids[rank::world])
   parts=[ids[r::ew] for r in range(ew)]
   return iter([parts[r][k*a.batch:(k+1)*a.batch] for k in range(per_rank//a.batch) for r in range(ew)])
  def set_epoch(self,e):self.epoch=e
 sampler=BalancedSampler();vs=DistributedSampler(val,num_replicas=world,rank=rank,shuffle=False) if world>1 else None
 if ew==1:tr=DataLoader(train,batch_size=a.batch,sampler=sampler,num_workers=a.workers,collate_fn=collate,pin_memory=True,persistent_workers=True,drop_last=True)
 else:tr=DataLoader(train,batch_sampler=sampler,num_workers=a.workers,collate_fn=collate,pin_memory=True,persistent_workers=True)
 vl=DataLoader(val,batch_size=a.batch,sampler=vs,num_workers=4,collate_fn=collate,pin_memory=True)
 model=Segmenter().to(device)
 if a.resume:model.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'])
 opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':a.lr},{'params':list(model.proj.parameters())+list(model.fuse.parameters())+list(model.head.parameters()),'lr':a.head_lr},{'params':model.detail.parameters(),'lr':a.head_lr/3}],weight_decay=.01)
 if world>1:model=DDP(model,device_ids=[local],find_unused_parameters=False)
 raw=model.module if world>1 else model
 start=time.time();best=0;step=0;total=a.epochs*(len(tr)//ew);model.train();opt.zero_grad(set_to_none=True)
 bn=[b for n,b in raw.named_buffers() if 'running_' in n or n.endswith('num_batches_tracked')];bn_saved=None
 for ep in range(a.epochs):
  sampler.set_epoch(ep);losses=[];epstart=time.time()
  for it,(x,bi,ci,m) in enumerate(tr):
   x,bi,ci,m=[v.to(device,non_blocking=True) for v in [x,bi,ci,m]]
   frac=step/max(total,1);mult=min(1,(step+1)/100)*(.1+.9*.5*(1+math.cos(math.pi*frac)))
   for g,lr in zip(opt.param_groups,[a.lr,a.head_lr,a.head_lr/3]):g['lr']=lr*mult
   with torch.autocast('cuda',dtype=torch.bfloat16):
    out=model(x)[bi,ci]
    out=F.interpolate(out[:,None].float(),size=m.shape[-2:],mode='bilinear',align_corners=False)[:,0]
    bce=F.binary_cross_entropy_with_logits(out,m,reduction='none').mean((1,2))
    probs=out.sigmoid();dice=1-(2*(probs*m).sum((1,2))+1)/(probs.sum((1,2))+m.sum((1,2))+1)
    loss=(bce+dice).mean()
   (loss/ew).backward();losses.append(loss.item())
   if ew>1:
    # Batch-norm running statistics follow the first per-rank batch of each step only, as in the
    # data-parallel run, where rank 0's buffers were broadcast before every forward pass. They are
    # restored after the backward pass, which still needs them unchanged.
    if it%ew==0:bn_saved=[b.clone() for b in bn]
    else:
     with torch.no_grad():
      for b,s in zip(bn,bn_saved):b.copy_(s)
   if (it+1)%ew:continue
   torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();opt.zero_grad(set_to_none=True);step+=1
   if rank==0 and (step%25==0 or step==1):print(json.dumps({'epoch':ep+1,'step':step,'loss':round(np.mean(losses[-25:]),4),'sec_per_step':round((time.time()-epstart)/((it+1)//ew),3),'hours':round((time.time()-start)/3600,3),'mem_GB':round(torch.cuda.max_memory_allocated()/1e9,1)}),flush=True)
   if a.steps and step>=a.steps:break
   if time.time()-start>a.max_hours*3600:break
  gi,ciou,catstats=validate(model,vl,device)
  if rank==0:
   print('VALIDATION',json.dumps({'epoch':ep+1,'giou':gi,'ciou':ciou,'loss':float(np.mean(losses)),'hours':(time.time()-start)/3600}),flush=True)
   state={'model':{k:v.detach().cpu() for k,v in raw.state_dict().items()},'epoch':ep+1,'giou':gi,'size':a.size,'args':vars(a)}
   dest=BASE/'artifacts'/f'{a.name}_last.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
   if gi>best:
    best=gi;dest=BASE/'artifacts'/f'{a.name}_best.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
    json.dump(catstats,open(BASE/'artifacts'/f'{a.name}_classes.json','w'))
  if world>1:dist.barrier()
  if a.steps and step>=a.steps:break
  if time.time()-start>a.max_hours*3600:break
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
