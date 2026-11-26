"""Optical-only building localization, supervised and pseudo-labelled."""
import argparse,json,time,os,random
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from advanced_model import AdvancedNet,small_state_dict
from advanced_data import LabeledCrops
from train_semi import PseudoCrops

def warm_start(model,ck):
 model.load_state_dict(ck,strict=False)
 target=model.state_dict()
 for i,(c,d) in enumerate(zip([64,128,256,512],[64,128,192,256])):
  prefix=f'loc_fuse.{i}.'
  for k in target:
   if k.startswith(prefix):
    source='fuse.'+k[len('loc_fuse.'):]
    if k==prefix+'0.0.weight':
     idx=list(range(c))+list(range(2*c,2*c+d))
     target[k]=ck[source][:,idx]
    else:target[k]=ck[source]
 for loc,src in [('loc16.','up16.'),('loc8.','up8.'),('loc4.','up4.'),('loc2.','up2.')]:
  for k in target:
   if k.startswith(loc):
    v=ck[src+k[len(loc):]]
    if loc=='loc2.' and k==loc+'0.0.weight':v=v[:,:160]
    target[k]=v
 for k in target:
  if k.startswith('loc1.0.') or k.startswith('loc1.1.'):
   v=ck['up1.'+k[len('loc1.'):]]
   if k=='loc1.0.0.weight':v=v[:,:67]
   target[k]=v
 target['loc1.2.weight']=ck['head.weight'][1:].mean(0,keepdim=True)-ck['head.weight'][:1]
 target['loc1.2.bias']=ck['head.bias'][1:].mean(0,keepdim=True)-ck['head.bias'][:1]+np.log(3.)
 model.load_state_dict(target)

def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',required=True);p.add_argument('--pseudo',required=True)
 p.add_argument('--out',default='weights/localizer.pt');p.add_argument('--iters',type=int,default=6000)
 p.add_argument('--batch',type=int,default=16);p.add_argument('--crop',type=int,default=384)
 p.add_argument('--seed',type=int,default=101);p.add_argument('--save-every',type=int,default=2000)
 p.add_argument('--lr',type=float,default=.00015);p.add_argument('--encoder-lr',type=float,default=.000015)
 p.add_argument('--sup-weight',type=float,default=1.);p.add_argument('--unsup-weight',type=float,default=1.5)
 p.add_argument('--schedule-iters',type=int,default=0)
 p.add_argument('--lora-rank',type=int,default=0);p.add_argument('--lora-layers',type=int,default=8)
 p.add_argument('--dino-lr',type=float,default=.00002)
 a=p.parse_args();torch.set_num_threads(6);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 ck=torch.load(a.resume,map_location='cpu',weights_only=False)
 cfg=dict(use_dino=True,tune_dino=0,event_dim=16,factorized=True,localization_only=True,
          foundation=ck.get('config',{}).get('foundation','v3'))
 model=AdvancedNet(**cfg).cuda()
 if ck.get('config',{}).get('localization_only',False):model.load_state_dict(ck['model'],strict=False)
 else:warm_start(model,ck['model'])
 del ck
 if a.lora_rank:
  from lora_training import install_lora,fold_lora_state
  install_lora(model,a.lora_rank,a.lora_layers);cfg['tune_dino']=a.lora_layers
 ds=LabeledCrops(crop=a.crop,length=a.iters*a.batch,seed=a.seed)
 us=PseudoCrops(a.pseudo,a.crop,a.iters*a.batch,a.seed+1)
 dl=DataLoader(ds,batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True)
 ul=DataLoader(us,batch_size=a.batch,num_workers=10,pin_memory=True,persistent_workers=True)
 groups=[{'params':[v for k,v in model.named_parameters() if v.requires_grad and not k.startswith(('dino.','opt.','sar.'))],'lr':a.lr},
         {'params':model.opt.parameters(),'lr':a.encoder_lr},
         {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith('dino.')],'lr':a.dino_lr}]
 opt=torch.optim.AdamW(groups,weight_decay=.02);model.train();t=time.time();out=Path(a.out)
 for step,((x,y,e),(u,q,ue)) in enumerate(zip(dl,ul),1):
  x,y,e=x.cuda(non_blocking=True),(y>0).cuda(non_blocking=True).float(),e.cuda(non_blocking=True)
  u,q,ue=u.cuda(non_blocking=True),q.cuda(non_blocking=True),ue.cuda(non_blocking=True)
  for g,lr in zip(opt.param_groups,[a.lr,a.encoder_lr,a.dino_lr]):g['lr']=lr*min(step/100,1)*(.1+.9*(1-step/max(a.iters,a.schedule_iters))**.9)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logits,aux,bld=model(torch.cat([x,u]),torch.cat([e,ue]),auxiliary=True)
   binary=logits[:,1].float()-logits[:,0].float();pred=binary[:a.batch].sigmoid()
   sup=F.binary_cross_entropy_with_logits(binary[:a.batch],y)
   sup+=.75*(1-(2*(pred*y).sum()+1)/(pred.sum()+y.sum()+1))
   ya=F.interpolate(y[:,None],size=bld.shape[-2:],mode='nearest')[:,0]
   sup+=.15*F.binary_cross_entropy_with_logits(bld[:a.batch,0].float(),ya)
   q=q/q.sum(1,keepdim=True).clamp_min(1e-5);pb=1-q[:,0]
   valid=(pb>.9)|(pb<.03)
   uloss=F.binary_cross_entropy_with_logits(binary[a.batch:],pb,reduction='none')
   uloss=(uloss*valid).sum()/valid.sum().clamp_min(1)
   loss=a.sup_weight*sup+a.unsup_weight*min(step/300,1)*uloss
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if step%100==0:print(json.dumps({'step':step,'loss':loss.item(),'supervised':sup.item(),'unsupervised':uloss.item(),'seconds':time.time()-t}),flush=True)
  if step%a.save_every==0 or step==a.iters:
   parameters=small_state_dict(model)
   if a.lora_rank:parameters=fold_lora_state(model,parameters)
   state={'model':parameters,'config':cfg,'args':vars(a),'step':step}
   torch.save(state,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
   numbered=out.with_name(out.stem+f'_{step}.pt')
   torch.save(state,str(numbered)+'.tmp');os.replace(str(numbered)+'.tmp',numbered)
 print('complete',time.time()-t,flush=True)
if __name__=='__main__':main()
