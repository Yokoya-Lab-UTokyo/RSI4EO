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
 def __init__(self,pseudo,crop,length,seed,return_weak=False,cutmix=0.,foreground=0.,class_balance=False,global_stats=False):
  self.x=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
  self.names=json.load(open('/app/cache/names.json'))
  self.events=[EVENTS.index(n.rsplit('_',1)[0]) for n in self.names]
  self.q=np.load(pseudo,mmap_mode='r')
  self.crop,self.length,self.seed=crop,length,seed
  self.return_weak=return_weak
  self.cutmix=cutmix
  self.foreground=foreground
  self.class_balance=class_balance
  self.global_stats=global_stats
  if global_stats:
   if return_weak or cutmix:raise ValueError('Global SAR statistics currently require fixed pseudo-labels and no CutMix')
   from global_sar_training import sar_histograms
   self.sar_hist=sar_histograms(self.x,'/app/cache/sar_hist.npy')
  self.groups=[[i for i,e in enumerate(self.events) if e==event] for event in range(14)]
  if foreground:
   present=np.asarray([np.any(self.q[i,::32,::32,0]<100) for i in range(len(self.names))])
   self.foreground_ids=np.flatnonzero(present)
   self.foreground_groups=[np.asarray([i for i in group if present[i]]) for group in self.groups]
  if class_balance:
   present=np.zeros((len(self.names),3),dtype=bool)
   for j in range(len(self.names)):
    coarse=self.q[j,::16,::16];hard=coarse.argmax(-1)
    for grade in range(1,4):present[j,grade-1]=np.any((hard==grade)&(coarse[:,:,grade]>127))
   self.grade_ids=[np.flatnonzero(present[:,g]) for g in range(3)]
   self.grade_groups=[[np.asarray([j for j in group if present[j,g]]) for group in self.groups] for g in range(3)]
 def __len__(self):return self.length
 def __getitem__(self,i):
  rng=np.random.default_rng(self.seed*10000000+i)
  # Mix event-uniform and tile-uniform sampling, optionally emphasizing buildings.
  focus=self.foreground>0 and rng.random()<self.foreground
  selected_grade=None
  if self.class_balance and focus:
   selected_grade=int(rng.integers(1,4));ids=self.grade_ids[selected_grade-1]
   if not len(ids):ids=self.foreground_ids;selected_grade=None
   groups=[] if selected_grade is None else [g for g in self.grade_groups[selected_grade-1] if len(g)]
   if groups and rng.random()<.5:ids=groups[int(rng.integers(len(groups)))]
   idx=int(rng.choice(ids))
  elif rng.random()<.5:
   idx=int(rng.choice(self.foreground_ids)) if focus else int(rng.integers(len(self.names)))
  else:
   event=int(rng.integers(14));group=self.foreground_groups[event] if focus else self.groups[event]
   if not len(group):group=self.groups[event]
   idx=int(rng.choice(group))
  size=min(1024,int(round(self.crop*np.exp(rng.uniform(np.log(.65),np.log(1.7))))))
  if focus:
   coarse=self.q[idx,::16,::16]
   grade=int(rng.integers(1,4)) if selected_grade is None else selected_grade
   points=np.argwhere((coarse.argmax(-1)==grade)&(coarse[:,:,grade]>127))
   if not len(points):points=np.argwhere(coarse[:,:,0]<100)
   if len(points):
    cy,cx=points[int(rng.integers(len(points)))];cy,cx=int(cy*16),int(cx*16)
    top,left=int(np.clip(cy-rng.integers(size),0,1024-size)),int(np.clip(cx-rng.integers(size),0,1024-size))
   else:top,left=rng.integers(1024-size+1,size=2)
  else:top,left=rng.integers(1024-size+1,size=2)
  x=cv2.resize(self.x[idx,top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
  q=cv2.resize(self.q[idx,top:top+size,left:left+size],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
  if rng.random()<self.cutmix:
   # Mixing two patches from one event preserves the event embedding and SAR domain.
   other=int(rng.choice(self.groups[self.events[idx]]))
   side=min(1024,int(round(self.crop*np.exp(rng.uniform(np.log(.65),np.log(1.7))))))
   oy,ox=rng.integers(1024-side+1,size=2)
   xx=cv2.resize(self.x[other,oy:oy+side,ox:ox+side],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
   qq=cv2.resize(self.q[other,oy:oy+side,ox:ox+side],(self.crop,self.crop),interpolation=cv2.INTER_LINEAR)
   hh,ww=rng.integers(self.crop//4,3*self.crop//4+1,size=2)
   yy,ll=int(rng.integers(self.crop-hh+1)),int(rng.integers(self.crop-ww+1))
   x[yy:yy+hh,ll:ll+ww]=xx[yy:yy+hh,ll:ll+ww]
   q[yy:yy+hh,ll:ll+ww]=qq[yy:yy+hh,ll:ll+ww]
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
  gamma,gain,offset=rng.uniform(.7,1.3),rng.uniform(.75,1.25),rng.uniform(-.04,.04)
  x[:,:,3]=(np.maximum(x[:,:,3],0)**gamma*gain+offset).clip(0,1)
  if rng.random()<.2:x[:,:,:3]=cv2.GaussianBlur(x[:,:,:3],(3,3),rng.uniform(.2,1.))
  result=(torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(q.transpose(2,0,1))),self.events[idx])
  if self.global_stats:
   from global_sar_training import transformed_stats,attach_stats
   result=(attach_stats(x,transformed_stats(self.sar_hist[idx],gamma,gain,offset)),)+result[1:]
  if self.return_weak:result=result+(torch.from_numpy(np.ascontiguousarray(weak.transpose(2,0,1))),)
  return result

def unsup_loss(logits,q,threshold=.8,soft=False,balance=False,hierarchical=False,grade_temperature=.8,grade_weight=1.,damage_threshold=None,damage_pseudo_weight=1.):
 q=q/(q.sum(1,keepdim=True).clamp_min(1e-5))
 if hierarchical:
  # Separate certainty about the footprint from certainty about its damage grade.
  # A confident building still teaches localization when its grade is ambiguous.
  z=logits.float();pb=1-q[:,0]
  binary=torch.logsumexp(z[:,1:],dim=1)-z[:,0]
  valid=(pb>.9)|(pb<.05)
  bl=F.binary_cross_entropy_with_logits(binary,pb,reduction='none')
  bl=(bl*valid).sum()/valid.sum().clamp_min(1)
  grade=q[:,1:]/q[:,1:].sum(1,keepdim=True).clamp_min(1e-6)
  confidence,grade_index=grade.max(1)
  cutoff=threshold if damage_threshold is None else torch.where(grade_index==1,damage_threshold,threshold)
  confident=(pb>.8)&(confidence>cutoff)
  target=grade.pow(1/grade_temperature);target=target/target.sum(1,keepdim=True).clamp_min(1e-6)
  gl=-(target*F.log_softmax(z[:,1:],dim=1)).sum(1)
  if damage_pseudo_weight!=1:gl=gl*torch.where(grade_index==1,damage_pseudo_weight,1.)
  # Normalize over all trusted pixels to avoid foreground-heavy gradients.
  gl=(gl*confident).sum()/valid.sum().clamp_min(1)
  return bl+grade_weight*gl,valid.float().mean()
 conf,y=q.max(1)
 thresholds=torch.tensor([.97,threshold,threshold,threshold],device=q.device)
 valid=conf>thresholds[y]
 w=torch.tensor([.5,1.,1.35,1.],device=q.device)
 if soft:
  # Retain the teacher's relative damage probabilities on confident footprints.
  building_conf=(1-q[:,0])>.8
  valid=valid|building_conf
  target=q.pow(1/.8);target=target/target.sum(1,keepdim=True).clamp_min(1e-6)
  loss=-(target*logits.float().log_softmax(1)*w[None,:,None,None]).sum(1)
 else:loss=F.cross_entropy(logits.float(),y,reduction='none',weight=w)
 if balance:
  fg=valid&(y>0);bg=valid&(y==0)
  loss=(loss*fg).sum()/fg.sum().clamp_min(1)+.3*(loss*bg).sum()/bg.sum().clamp_min(1)
 else:loss=(loss*valid).sum()/valid.sum().clamp_min(1)
 # Binary supervision remains useful where the damage category is ambiguous.
 pb=(1-q[:,0]);p=logits.float().softmax(1)
 bv=(pb>.9)|(pb<.05)
 building_logit=torch.logsumexp(logits.float()[:,1:],dim=1)-logits.float()[:,0]
 bl=F.binary_cross_entropy_with_logits(building_logit,pb,reduction='none')
 bl=(bl*bv).sum()/bv.sum().clamp_min(1)
 return loss+.2*bl,valid.float().mean()

def conditional_supervised(outputs,y):
 z,aux,_=outputs
 positive=y>0;target=(y-1).clamp_min(0)
 weights=torch.tensor([1.,1.35,1.],device=y.device)
 ce=F.cross_entropy(z[:,1:].float(),target,weight=weights,reduction='none')
 ce=(ce*positive).sum()/(weights[target]*positive).sum().clamp_min(1)
 probability=z[:,1:].float().softmax(1)*positive[:,None]
 one=F.one_hot(target,3).permute(0,3,1,2).float()*positive[:,None]
 intersection=(probability*one).sum((0,2,3));den=(probability+one).sum((0,2,3))
 dice=(1-(2*intersection+1)/(den+1)).mean()
 ya=F.interpolate(y[:,None].float(),size=aux.shape[-2:],mode='nearest')[:,0].long()
 al=F.cross_entropy(aux[:,1:].float(),(ya-1).clamp_min(0),reduction='none')
 al=(al*(ya>0)).sum()/(ya>0).sum().clamp_min(1)
 return ce+.65*dice+.2*al

def conditional_unsupervised(logits,q,threshold,temperature):
 q=q/q.sum(1,keepdim=True).clamp_min(1e-6)
 building=1-q[:,0];grade=q[:,1:]/q[:,1:].sum(1,keepdim=True).clamp_min(1e-6)
 valid=(building>.8)&(grade.max(1).values>threshold)
 target=grade.pow(1/temperature);target=target/target.sum(1,keepdim=True).clamp_min(1e-6)
 loss=-(target*logits[:,1:].float().log_softmax(1)).sum(1)
 return (loss*valid).sum()/valid.sum().clamp_min(1),valid.float().mean()

def grade_prior_loss(logits,q):
 q=q/q.sum(1,keepdim=True).clamp_min(1e-6)
 pb=1-q[:,0:1];weight=pb*(pb>.8)
 denominator=weight.sum((2,3)).clamp_min(1)
 target=q[:,1:]/q[:,1:].sum(1,keepdim=True).clamp_min(1e-6)
 target=(target*weight).sum((2,3))/denominator
 prediction=(logits[:,1:].float().softmax(1)*weight).sum((2,3))/denominator
 divergence=(target*(target.clamp_min(1e-8).log()-prediction.clamp_min(1e-8).log())).sum(1)
 valid=weight.sum((1,2,3))>64
 return (divergence*valid).sum()/valid.sum().clamp_min(1)

def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',required=True);p.add_argument('--pseudo',required=True)
 p.add_argument('--out',required=True);p.add_argument('--iters',type=int,default=8000)
 p.add_argument('--batch',type=int,default=12);p.add_argument('--crop',type=int,default=384)
 p.add_argument('--lr',type=float,default=.00015);p.add_argument('--encoder-lr',type=float,default=.000015)
 p.add_argument('--unsup-weight',type=float,default=1.);p.add_argument('--threshold',type=float,default=.8)
 p.add_argument('--seed',type=int,default=51);p.add_argument('--save-every',type=int,default=2000)
 p.add_argument('--damage-weight',type=float,default=0.)
 p.add_argument('--tune-sar-dino',type=int,default=None);p.add_argument('--sar-dino-pretrained',default='')
 p.add_argument('--add-sar-dino',choices=['v2','v3'],default=None)
 p.add_argument('--ema',action='store_true');p.add_argument('--feature-dropout',type=float,default=None)
 p.add_argument('--foundation',choices=['v2','v3'],default=None)
 p.add_argument('--tune-dino',type=int,default=None)
 p.add_argument('--match-radius',type=int,default=None)
 p.add_argument('--prior-weights',default='');p.add_argument('--unfreeze-sar',action='store_true')
 p.add_argument('--cutmix',type=float,default=0.)
 p.add_argument('--foreground-sample',type=float,default=0.)
 p.add_argument('--class-balanced-crops',action='store_true')
 p.add_argument('--global-sar-stats',action='store_true')
 p.add_argument('--soft-pseudo',action='store_true');p.add_argument('--balance-pseudo',action='store_true')
 p.add_argument('--hierarchical-pseudo',action='store_true')
 p.add_argument('--sup-weight',type=float,default=1.)
 p.add_argument('--grade-temperature',type=float,default=.8);p.add_argument('--pseudo-grade-weight',type=float,default=1.)
 p.add_argument('--damage-pseudo-threshold',type=float,default=None);p.add_argument('--damage-pseudo-weight',type=float,default=1.)
 p.add_argument('--prior-consistency',type=float,default=0.)
 p.add_argument('--schedule-iters',type=int,default=0)
 p.add_argument('--pseudo-warmup',type=int,default=500)
 p.add_argument('--reset-decoder',action='store_true')
 p.add_argument('--grade-only',action='store_true')
 p.add_argument('--dino-lr',type=float,default=None)
 p.add_argument('--lora-rank',type=int,default=0);p.add_argument('--lora-layers',type=int,default=8)
 p.add_argument('--sar-lora-rank',type=int,default=0);p.add_argument('--sar-lora-layers',type=int,default=24)
 p.add_argument('--optical-drop',type=float,default=0.)
 p.add_argument('--lovasz-weight',type=float,default=0.);p.add_argument('--lovasz-pseudo',type=float,default=0.)
 p.add_argument('--expected-sar-pretrained',default='')
 p.add_argument('--sar-backbone',choices=['resnet','swin','mamba'],default=None)
 p.add_argument('--stop-at',type=int,default=0,help='Stop after this step (0: run all steps).');a=p.parse_args()
 if a.lovasz_weight or a.lovasz_pseudo:
  import importlib.util
  specification=importlib.util.spec_from_file_location('bright_lovasz','/opt/reference/bright/bda_benchmark/util_func/lovasz_loss.py')
  lovasz_module=importlib.util.module_from_spec(specification);specification.loader.exec_module(lovasz_module)
  lovasz=lovasz_module.lovasz_softmax
 torch.set_num_threads(6);cv2.setNumThreads(0)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 ck=torch.load(a.resume,map_location='cpu',weights_only=False);cfg=ck['config']
 retained_optical_layers=cfg.get('tune_dino',0)
 if a.add_sar_dino:
  if cfg.get('sar_dino') or cfg.get('dino_difference') or cfg.get('expected_sar') or cfg.get('aligned'):
   raise ValueError('Adding SAR DINO requires an ordinary optical/SAR checkpoint')
  if cfg.get('foundation','v3')!=a.add_sar_dino:
   raise ValueError('Difference features require matching optical and SAR foundations')
  if not a.sar_dino_pretrained:raise ValueError('The added SAR branch requires adapted weights')
  for i,channels in enumerate([64,128,192,256]):
   key=f'fuse.{i}.0.0.weight';old=ck['model'][key]
   width=cfg.get('event_dim',16) if i>=2 else 0
   expanded=old.new_zeros(old.shape[0],old.shape[1]+channels+65,*old.shape[2:])
   if width:
    expanded[:,:old.shape[1]-width]=old[:,:-width];expanded[:,-width:]=old[:,-width:]
   else:expanded[:,:old.shape[1]]=old
   ck['model'][key]=expanded
  cfg.update(sar_dino=True,adapted_sar=True,dino_difference=True,sar_foundation=a.add_sar_dino)
 if a.expected_sar_pretrained:
  if not cfg.get('expected_sar',False):
   for i in range(4):
    key=f'fuse.{i}.0.0.weight';old=ck['model'][key]
    width=cfg.get('event_dim',16) if i>=2 else 0
    expanded=old.new_zeros(old.shape[0],old.shape[1]+66,*old.shape[2:])
    if width:
     expanded[:,:old.shape[1]-width]=old[:,:-width];expanded[:,-width:]=old[:,-width:]
    else:expanded[:,:old.shape[1]]=old
    ck['model'][key]=expanded
  cfg['expected_sar']=True;cfg['freeze_sar']=True
 if a.sar_backbone is not None and a.sar_backbone!=cfg.get('sar_backbone','resnet'):
  cfg['sar_backbone']=a.sar_backbone;cfg['freeze_sar']=False
  ck['model']={k:v for k,v in ck['model'].items() if not k.startswith('sar.') or k.startswith('sar.stem.')}
 if a.tune_sar_dino is not None:cfg['tune_sar_dino']=a.tune_sar_dino
 if a.tune_dino is not None:cfg['tune_dino']=a.tune_dino
 if a.match_radius is not None:cfg['match_radius']=a.match_radius
 if a.unfreeze_sar:cfg['freeze_sar']=False
 if a.feature_dropout is not None:cfg['dropout']=a.feature_dropout
 if a.foundation is not None and a.foundation!=cfg.get('foundation','v3'):
  cfg['foundation']=a.foundation
  retained_optical_layers=0
  ck['model']={k:v for k,v in ck['model'].items() if not k.startswith(('dino.','dproj.'))}
 if a.lora_rank:cfg['tune_dino']=0
 if a.reset_decoder:
  # Keep learned image encoders while fitting a fresh decoder to the broad teacher set.
  prefixes=('dproj.','sproj.','change_proj.','fuse.','up','head.','aux.','building.','event.')
  ck['model']={k:v for k,v in ck['model'].items() if not k.startswith(prefixes)}
  cfg['freeze_cnn']=True
 model=AdvancedNet(**cfg).cuda();model.load_state_dict(ck['model'],strict=False);del ck
 if a.global_sar_stats:
  if cfg.get('sar_dino') or cfg.get('expected_sar') or a.ema:raise ValueError('Global SAR statistics require a single trainable SAR encoder without EMA')
  from global_sar_training import GlobalStatsLabeled,install_global_sar_hook
  install_global_sar_hook(model)
 if a.lora_rank:
  from lora_training import install_lora,fold_lora_state
  install_lora(model,a.lora_rank,a.lora_layers)
 # Previously adapted blocks remain different from /opt even if now frozen.
 # Keep them in exported checkpoints and prevent base-feature cache reuse.
 model.tune_dino=max(model.tune_dino,retained_optical_layers)
 cfg['tune_dino']=model.tune_dino
 if a.optical_drop:
  from training_regularization import install_optical_dropout
  install_optical_dropout(model,a.optical_drop)
 if a.sar_dino_pretrained:
  pre=torch.load(a.sar_dino_pretrained,map_location='cpu',weights_only=False)
  model.sdino.load_state_dict(pre['model'])
  if cfg.get('dino_difference'):model.feature_center.copy_(pre['center'].reshape(1,1024,1,1))
 if a.sar_lora_rank:
  from lora_training import install_sar_lora,fold_lora_state
  install_sar_lora(model,a.sar_lora_rank,a.sar_lora_layers);cfg['tune_sar_dino']=a.sar_lora_layers
 if a.expected_sar_pretrained:
  pre=torch.load(a.expected_sar_pretrained,map_location='cpu',weights_only=False)
  model.expected_head.load_state_dict(pre['model'])
  source=torch.load(pre['args']['source'],map_location='cpu',weights_only=False)
  model.sar.load_state_dict({k[4:]:v for k,v in source['model'].items() if k.startswith('sar.')})
  del pre,source
 teacher=copy.deepcopy(model).eval().requires_grad_(False) if a.ema else None
 if teacher is not None and not model.tune_dino:teacher.dino=model.dino
 ds=(GlobalStatsLabeled if a.global_sar_stats else LabeledCrops)(crop=a.crop,length=a.iters*a.batch,seed=a.seed)
 us=PseudoCrops(a.pseudo,a.crop,a.iters*a.batch,a.seed+1,return_weak=a.ema,cutmix=a.cutmix,foreground=a.foreground_sample,class_balance=a.class_balanced_crops,global_stats=a.global_sar_stats)
 dl=DataLoader(ds,batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True)
 ul=DataLoader(us,batch_size=a.batch,num_workers=10,pin_memory=True,persistent_workers=True)
 groups=[{'params':[v for k,v in model.named_parameters() if v.requires_grad and (not k.startswith(('dino.','sdino.','opt.','sar.')) or k.startswith('sar.adapters.'))],'lr':a.lr},
         {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('opt.','sar.')) and not k.startswith('sar.adapters.')],'lr':a.encoder_lr},
         {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('dino.','sdino.'))],'lr':a.encoder_lr*.1 if a.dino_lr is None else a.dino_lr}]
 opt=torch.optim.AdamW(groups,weight_decay=.02);base=[g['lr'] for g in groups]
 prior_weights=torch.from_numpy(np.load(a.prior_weights)).cuda() if a.prior_weights else None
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
  for g,lr in zip(opt.param_groups,base):g['lr']=lr*min(step/100,1)*(.1+.9*(1-step/max(a.iters,a.schedule_iters))**.9)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if a.global_sar_stats:
    model.sar.training_global_stats=torch.cat([x[:,4:6,:1,:1],u[:,4:6,:1,:1]])
    x,u=x[:,:4],u[:,:4]
   outputs=model(torch.cat([x,u]),torch.cat([e,ue]),auxiliary=True)
   if a.grade_only:
    ls=conditional_supervised(tuple(o[:a.batch] for o in outputs),y)
    lu,valid=conditional_unsupervised(outputs[0][a.batch:],q,a.threshold,a.grade_temperature)
   else:
    ls=loss_fn(tuple(o[:a.batch] for o in outputs),y,a.damage_weight,prior_weights[e] if prior_weights is not None else None)
    lu,valid=unsup_loss(outputs[0][a.batch:],q,a.threshold,a.soft_pseudo,a.balance_pseudo,a.hierarchical_pseudo,a.grade_temperature,a.pseudo_grade_weight,a.damage_pseudo_threshold,a.damage_pseudo_weight)
   if a.prior_consistency:lu=lu+a.prior_consistency*grade_prior_loss(outputs[0][a.batch:],q)
   if a.lovasz_weight:
    ls=ls+a.lovasz_weight*lovasz(outputs[0][:a.batch,:,::2,::2].float().softmax(1),y[:,::2,::2].contiguous())
   if a.lovasz_pseudo:
    target=q/q.sum(1,keepdim=True).clamp_min(1e-6);confidence,grade=target.max(1)
    cutoff=torch.where(grade==0,.97,a.threshold);grade=torch.where(confidence>cutoff,grade,255)
    lu=lu+a.lovasz_pseudo*lovasz(outputs[0][a.batch:,:,::2,::2].float().softmax(1),grade[:,::2,::2].contiguous(),ignore=255)
   loss=a.sup_weight*ls+a.unsup_weight*min(step/max(1,a.pseudo_warmup),1)*lu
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
   parameters=small_state_dict(chosen)
   if a.lora_rank or a.sar_lora_rank:parameters=fold_lora_state(chosen,parameters)
   state={'model':parameters,'config':cfg,'args':vars(a),'step':step,'iou':iou}
   torch.save(state,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
   numbered=out.with_name(out.stem+f'_{step}.pt')
   torch.save(state,str(numbered)+'.tmp');os.replace(str(numbered)+'.tmp',numbered)
  if a.stop_at and step>=a.stop_at:break
 print('complete',time.time()-t,flush=True)

if __name__=='__main__':main()
