import os,argparse,json,time,math,random
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from refinement_distribution import DistributionRefiner as FusionRefiner
from refinement_data import RefinePairs
from refinement_model import adapt_input_weight

def loss_fn(out,g,inlier_weight=0.):
 p=out['pred'];logits=out['logits'];base=out['base']
 valid=(g>=-128)&(g<64);target=torch.where(valid,g,torch.zeros_like(g));err=(p-target).abs()
 loss=(F.smooth_l1_loss(p,target,beta=1.,reduction='none').clamp_max(20)*valid).sum()/valid.sum().clamp_min(1)
 for dim in (-1,-2):
  pd=p.diff(dim=dim);gd=target.diff(dim=dim)
  if dim==-1:mask=valid[...,:-1]&valid[...,1:]
  else:mask=valid[...,:-1,:]&valid[...,1:,:]
  loss+=.05*((pd-gd).abs().clamp_max(5)*mask).sum()/mask.sum().clamp_min(1)
 radius=(logits.shape[1]-1)//2
 residual=(target-base.detach()).clamp(-radius,radius)+radius
 lo=residual.floor().long();hi=(lo+1).clamp_max(2*radius);fraction=residual-lo
 lp=logits.log_softmax(1);ce=-(1-fraction)*lp.gather(1,lo)-fraction*lp.gather(1,hi)
 loss=.35*loss+.7*(ce*valid).sum()/valid.sum().clamp_min(1)
 if inlier_weight:
  bins=torch.arange(-radius,radius+1,device=logits.device,dtype=logits.dtype).reshape(1,-1,1,1)
  overlap=(3.5-(bins-(target-base.detach())).abs()).clamp(0,1)
  mass=(logits.softmax(1)*overlap).sum(1,keepdim=True).clamp_min(1e-6)
  loss+=inlier_weight*(-mass.log()*valid).sum()/valid.sum().clamp_min(1)
 err=(out['d1pred']-target).abs()
 return loss,((err>3)&valid).sum()/valid.sum().clamp_min(1),(err*valid).sum()/valid.sum().clamp_min(1)

@torch.inference_mode()
def validate(model,loader,device):
 model.eval();s=torch.zeros(4,device=device,dtype=torch.float64)
 for batch in loader:
  batch=[x.to(device,non_blocking=True) for x in batch];g=batch[-1];ok=(g>=-128)&(g<64)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=model(*batch[:-1])
  er=(p-g).abs();base=(batch[3].mean(1,keepdim=True)-g).abs()
  s+=torch.stack([ok.sum(),((er>3)&ok).sum(),(er*ok).sum(),((base>3)&ok).sum()])
 if dist.is_initialized():dist.all_reduce(s)
 return dict(score=(1-s[1]/s[0]).item(),epe=(s[2]/s[0]).item(),base_score=(1-s[3]/s[0]).item())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--teachers',nargs='+',default=['/app/refine_teachers/base','/app/refine_teachers/aligned']);ap.add_argument('--physical',default='/app/aligned_base')
 ap.add_argument('--inlier-weight',type=float,default=0.)
 ap.add_argument('--radius',type=int,default=16);ap.add_argument('--base-teachers',type=int,default=0)
 ap.add_argument('--width',type=int,default=1)
 ap.add_argument('--confidences',nargs='+');ap.add_argument('--matching',action='store_true');ap.add_argument('--dual-dino',action='store_true');ap.add_argument('--bias-jitter',type=float,default=0.);ap.add_argument('--sgm-dir')
 ap.add_argument('--freeze-bn',action='store_true');ap.add_argument('--city-balance',action='store_true');ap.add_argument('--norm',choices=['batch','pixel'],default='batch');ap.add_argument('--steps',type=int,default=6000);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--crop',nargs=2,type=int,default=[384,512]);ap.add_argument('--lr',type=float,default=.0005);ap.add_argument('--out',default='weights/refinement.pt');ap.add_argument('--seed',type=int,default=718);ap.add_argument('--val-every',type=int,default=500);ap.add_argument('--all-data',action='store_true');ap.add_argument('--resume');ap.add_argument('--max-seconds',type=int,default=13500);args=ap.parse_args()
 rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1));torch.set_num_threads(3);torch.cuda.set_device(local);device=torch.device('cuda',local)
 if world>1:dist.init_process_group('nccl')
 torch.manual_seed(args.seed+rank);np.random.seed(args.seed+rank);random.seed(args.seed+rank);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 valids=json.load(open('local_val.json'));ids=sorted(p.stem for p in Path('/app/data/train/labels').glob('*.tif'));trainids=ids if args.all_data else [i for i in ids if i not in valids]
 if args.city_balance:
  cities=json.load(open('/app/data/train/cities.json'));trainids=[i for i in trainids for _ in range(5 if cities[i]=='Shaoguan' else (2 if cities[i]=='Kunming' else 1))]
 ds=RefinePairs(trainids,args.teachers,args.physical,tuple(args.crop),confidences=args.confidences,matching=args.matching,dual_dino=args.dual_dino,bias_jitter=args.bias_jitter,sgm_dir=args.sgm_dir);sampler=DistributedSampler(ds,seed=args.seed) if world>1 else None
 loader=DataLoader(ds,batch_size=args.batch,sampler=sampler,shuffle=sampler is None,num_workers=4,pin_memory=True,drop_last=True,persistent_workers=True)
 vl=DataLoader(RefinePairs(valids[rank::world],args.teachers,args.physical,augment=False,confidences=args.confidences,matching=args.matching,dual_dino=args.dual_dino,sgm_dir=args.sgm_dir),batch_size=1,num_workers=2,pin_memory=True)
 raw=FusionRefiner(len(args.teachers),args.norm,radius=args.radius,width=args.width,confidence=bool(args.confidences),matching=args.matching,semantic_channels=4096 if args.dual_dino else 2048,sgm=bool(args.sgm_dir),base_teachers=args.base_teachers or None).to(device)
 if args.resume:
  source=torch.load(args.resume,map_location='cpu',weights_only=False);old=source['model'];state=raw.state_dict()
  for key,value in old.items():
   if key in state and value.shape==state[key].shape:state[key]=value
  if old['out.weight'].shape!=state['out.weight'].shape:
   old_radius=(old['out.weight'].shape[0]-1)//2
   for j in range(2*args.radius+1):
    source_index=max(0,min(2*old_radius,j-args.radius+old_radius))
    state['out.weight'][j]=old['out.weight'][source_index]
    state['out.bias'][j]=old['out.bias'][source_index]-.5*max(0,abs(j-args.radius)-old_radius)
  key='enc0.0.0.weight'
  if old[key].shape!=state[key].shape:
   if old[key].shape[0]!=state[key].shape[0]:raise ValueError('Initialize the requested width before changing matcher inputs')
   state[key]=adapt_input_weight(old[key],source['config']['teachers'],len(args.teachers),source['config'].get('confidence',False),bool(args.confidences),source['config'].get('matching',False),args.matching,source['config'].get('sgm',False),bool(args.sgm_dir))
  key='dino.0.0.weight'
  if old[key].shape!=state[key].shape:
   state[key].zero_();state[key][:,:old[key].shape[1]]=old[key]
  raw.load_state_dict(state)
 model=DDP(raw,device_ids=[local]) if world>1 else raw
 opt=torch.optim.AdamW(raw.parameters(),lr=args.lr,weight_decay=1e-4)
 start=time.time();step=0;epoch=0;best=0.;records=[]
 def save(path):
  tmp=str(path)+'.tmp';torch.save({'model':raw.state_dict(),'config':raw.config,'kind':'distribution','step':step,'args':vars(args)},tmp);os.replace(tmp,path)
 if rank==0:print(json.dumps({'start':vars(args),'parameters':sum(p.numel() for p in raw.parameters())}),flush=True)
 while step<args.steps:
  if sampler:sampler.set_epoch(epoch)
  model.train()
  if args.freeze_bn:
   for module in raw.modules():
    if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
  for batch in loader:
   if step>=args.steps:break
   batch=[x.to(device,non_blocking=True) for x in batch];g=batch[-1]
   lr=args.lr*(.05+.95*.5*(1+math.cos(math.pi*step/args.steps)))*min(1,(step+1)/100)
   for group in opt.param_groups:group['lr']=lr
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):p=model(*batch[:-1])
   loss,d1,epe=loss_fn(p,g,args.inlier_weight);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();step+=1;records.append([loss.item(),d1.item(),epe.item()])
   if step%25==0:
    if rank==0:
     av=np.mean(records,0);print(json.dumps({'step':step,'loss':float(av[0]),'d1':float(av[1]),'epe':float(av[2]),'seconds':round(time.time()-start,1)}),flush=True)
    records=[]
   if step%250==0:
    if rank==0:save(args.out)
    if world>1:dist.barrier()
   if args.val_every and step%args.val_every==0:
    result=validate(raw,vl,device)
    if rank==0:
     print(json.dumps({'step':step,'validation':result,'seconds':round(time.time()-start,1)}),flush=True)
     if result['score']>best:best=result['score'];save(args.out.replace('.pt','_best.pt'))
    model.train()
    if args.freeze_bn:
     for module in raw.modules():
      if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
   if step%25==0:
    stop=torch.tensor(int(time.time()-start>args.max_seconds),device=device)
    if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
    if stop.item():step=args.steps;break
  epoch+=1
 if rank==0:save(args.out);print('TRAINING COMPLETE',step,round(time.time()-start,1),flush=True)
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
