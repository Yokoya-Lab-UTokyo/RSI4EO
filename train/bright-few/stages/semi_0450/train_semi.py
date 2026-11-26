"""Confidence-filtered self-training on the 2,904 unlabelled training pairs."""
import argparse,json,time,random,os,copy
from pathlib import Path
import cv2,numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from advanced_model import AdvancedNet,EVENTS,small_state_dict
from advanced_data import LabeledCrops
from train_advanced import loss_fn,validate

class PseudoCrops(Dataset):
 def __init__(self,pseudo,crop,length,seed,return_weak=False):
  self.x=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
  self.names=json.load(open('/app/cache/names.json'))
  self.events=[EVENTS.index(n.rsplit('_',1)[0]) for n in self.names]
  self.q=np.load(pseudo,mmap_mode='r')
  self.crop,self.length,self.seed=crop,length,seed
  self.return_weak=return_weak
  self.groups=[[i for i,e in enumerate(self.events) if e==event] for event in range(14)]
 def __len__(self):return self.length
 def __getitem__(self,i):
  rng=np.random.default_rng(self.seed*10000000+i)
  # Mix event-uniform and tile-uniform sampling.
  if rng.random()<.5:idx=int(rng.integers(len(self.names)))
  else:idx=int(rng.choice(self.groups[int(rng.integers(14))]))
  size=min(1024,int(round(self.crop*np.exp(rng.uniform(np.log(.65),np.log(1.7))))))
  top,left=rng.integers(1024-size+1,size=2)
  x=cv2.resize(self.x[idx,top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
  q=cv2.resize(self.q[idx,top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
  k=int(rng.integers(4));x,q=np.rot90(x,k),np.rot90(q,k)
  if rng.random()<.5:x,q=x[:,::-1],q[:,::-1]
  x=x.astype('float32')/255;q=q.astype('float32')/255
  weak=x.copy() if self.return_weak else None
  optical=x[:,:,:3]
  optical=optical*rng.uniform(.65,1.35)+rng.uniform(-.12,.12)
  optical=(optical-optical.mean((0,1),keepdims=True))*rng.uniform(.65,1.35)+optical.mean((0,1),keepdims=True)
  optical*=rng.uniform(.8,1.2,(1,1,3))
  if rng.random()<.25:
   optical=.5*optical+.5*optical.mean(-1,keepdims=True)
  x[:,:,:3]=optical.clip(0,1)
  x[:,:,3]=(np.maximum(x[:,:,3],0)**rng.uniform(.7,1.3)*rng.uniform(.75,1.25)+rng.uniform(-.04,.04)).clip(0,1)
  if rng.random()<.2:x[:,:,:3]=cv2.GaussianBlur(x[:,:,:3],(3,3),rng.uniform(.2,1.))
  result=(torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(q.transpose(2,0,1))),self.events[idx])
  if self.return_weak:result=result+(torch.from_numpy(np.ascontiguousarray(weak.transpose(2,0,1))),)
  return result

def unsup_loss(logits,q,threshold=.8):
 q=q/(q.sum(1,keepdim=True).clamp_min(1e-5))
 conf,y=q.max(1)
 thresholds=torch.tensor([.97,threshold,threshold,threshold],device=q.device)
 valid=conf>thresholds[y]
 w=torch.tensor([.5,1.,1.35,1.],device=q.device)
 loss=F.cross_entropy(logits.float(),y,reduction='none',weight=w)
 loss=(loss*valid).sum()/valid.sum().clamp_min(1)
 # Binary supervision remains useful where the damage category is ambiguous.
 pb=(1-q[:,0]);p=logits.float().softmax(1)
 bv=(pb>.9)|(pb<.05)
 building_logit=torch.logsumexp(logits.float()[:,1:],dim=1)-logits.float()[:,0]
 bl=F.binary_cross_entropy_with_logits(building_logit,pb,reduction='none')
 bl=(bl*bv).sum()/bv.sum().clamp_min(1)
 return loss+.2*bl,valid.float().mean()

def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',required=True);p.add_argument('--pseudo',required=True)
 p.add_argument('--out',required=True);p.add_argument('--iters',type=int,default=8000)
 p.add_argument('--batch',type=int,default=12);p.add_argument('--crop',type=int,default=384)
 p.add_argument('--lr',type=float,default=.00015);p.add_argument('--encoder-lr',type=float,default=.000015)
 p.add_argument('--unsup-weight',type=float,default=1.);p.add_argument('--threshold',type=float,default=.8)
 p.add_argument('--seed',type=int,default=51);p.add_argument('--save-every',type=int,default=2000)
 p.add_argument('--damage-weight',type=float,default=0.)
 p.add_argument('--tune-sar-dino',type=int,default=None);p.add_argument('--sar-dino-pretrained',default='')
 p.add_argument('--ema',action='store_true');p.add_argument('--feature-dropout',type=float,default=None)
 p.add_argument('--foundation',choices=['v2','v3'],default=None)
 p.add_argument('--tune-dino',type=int,default=None)
 a=p.parse_args()
 torch.set_num_threads(6);cv2.setNumThreads(0)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 ck=torch.load(a.resume,map_location='cpu',weights_only=False);cfg=ck['config']
 if a.tune_sar_dino is not None:cfg['tune_sar_dino']=a.tune_sar_dino
 if a.tune_dino is not None:cfg['tune_dino']=a.tune_dino
 if a.feature_dropout is not None:cfg['dropout']=a.feature_dropout
 if a.foundation is not None and a.foundation!=cfg.get('foundation','v3'):
  cfg['foundation']=a.foundation
  ck['model']={k:v for k,v in ck['model'].items() if not k.startswith(('dino.','dproj.'))}
 model=AdvancedNet(**cfg).cuda();model.load_state_dict(ck['model'],strict=False);del ck
 if a.sar_dino_pretrained:
  pre=torch.load(a.sar_dino_pretrained,map_location='cpu',weights_only=False)
  model.sdino.load_state_dict(pre['model'])
  if cfg.get('dino_difference'):model.feature_center.copy_(pre['center'].reshape(1,1024,1,1))
 teacher=copy.deepcopy(model).eval().requires_grad_(False) if a.ema else None
 if teacher is not None and not model.tune_dino:teacher.dino=model.dino
 ds=LabeledCrops(crop=a.crop,length=a.iters*a.batch,seed=a.seed)
 us=PseudoCrops(a.pseudo,a.crop,a.iters*a.batch,a.seed+1,return_weak=a.ema)
 dl=DataLoader(ds,batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True)
 ul=DataLoader(us,batch_size=a.batch,num_workers=10,pin_memory=True,persistent_workers=True)
 groups=[{'params':[v for k,v in model.named_parameters() if v.requires_grad and not k.startswith(('dino.','sdino.','opt.','sar.'))],'lr':a.lr},
         {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('opt.','sar.'))],'lr':a.encoder_lr},
         {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('dino.','sdino.'))],'lr':a.encoder_lr*.1}]
 opt=torch.optim.AdamW(groups,weight_decay=.02);base=[g['lr'] for g in groups]
 model.train();t=time.time();out=Path(a.out);out.parent.mkdir(exist_ok=True,parents=True)
 for step,((x,y,e),unlabeled) in enumerate(zip(dl,ul),1):
  u,q,ue=unlabeled[:3]
  x,y,e=x.cuda(non_blocking=True),y.cuda(non_blocking=True),e.cuda(non_blocking=True)
  u,q,ue=u.cuda(non_blocking=True),q.cuda(non_blocking=True),ue.cuda(non_blocking=True)
  if teacher is not None:
   weak=unlabeled[3].cuda(non_blocking=True)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    qt=teacher(weak,ue).float().softmax(1)
    q=.5*q/q.sum(1,keepdim=True).clamp_min(1e-5)+.5*qt
  for g,lr in zip(opt.param_groups,base):g['lr']=lr*min(step/100,1)*(.1+.9*(1-step/a.iters)**.9)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   outputs=model(torch.cat([x,u]),torch.cat([e,ue]),auxiliary=True)
   ls=loss_fn(tuple(o[:a.batch] for o in outputs),y,a.damage_weight)
   lu,valid=unsup_loss(outputs[0][a.batch:],q,a.threshold)
   loss=ls+a.unsup_weight*min(step/500,1)*lu
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if teacher is not None:
   with torch.no_grad():
    decay=min(.999,1-1/(step+1))
    ts=dict(teacher.named_parameters())
    for name,param in model.named_parameters():
     if param.requires_grad:ts[name].lerp_(param,1-decay)
    tb=dict(teacher.named_buffers())
    for name,buf in model.named_buffers():
     if not name.startswith('dino.'):tb[name].copy_(buf)
  if step%100==0:print(json.dumps({'step':step,'loss':loss.item(),'supervised':ls.item(),'unsupervised':lu.item(),'valid':valid.item(),'seconds':time.time()-t}),flush=True)
  if step%a.save_every==0 or step==a.iters:
   chosen=teacher if teacher is not None else model
   iou=validate(chosen,ds,False)
   if teacher is not None:teacher.eval()
   print(json.dumps({'step':step,'train_iou':iou}),flush=True)
   state={'model':small_state_dict(chosen),'config':cfg,'args':vars(a),'step':step,'iou':iou}
   torch.save(state,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
   torch.save(state,out.with_name(out.stem+f'_{step}.pt'))
 print('complete',time.time()-t,flush=True)

if __name__=='__main__':main()
