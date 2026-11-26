import os,time,json,argparse,random,math
from pathlib import Path
import numpy as np,torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import get_peft_model,LoraConfig,PeftModel
from qwen_data import QwenData,QwenCollator,QWEN,BASE
torch.set_num_threads(8)
def save_checkpoint(model,dest,args):
 dest=Path(dest);model.save_pretrained(dest)
 if getattr(model,'_save_vision',False):
  state={k:v.detach().cpu() for k,v in model.get_base_model().model.visual.state_dict().items()}
  torch.save(state,dest/'vision.pt.tmp');os.replace(dest/'vision.pt.tmp',dest/'vision.pt')
 json.dump(vars(args),open(dest/'training_args.json','w'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fine-only',action='store_true');ap.add_argument('--model',default=QWEN);ap.add_argument('--batch',type=int,default=6);ap.add_argument('--accum',type=int,default=2);ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--size',type=int,default=768);ap.add_argument('--lr',type=float,default=1e-4);ap.add_argument('--rank',type=int,default=32);ap.add_argument('--seed',type=int,default=33);ap.add_argument('--name',default='qwen_v1');ap.add_argument('--resume');ap.add_argument('--steps',type=int,default=0);ap.add_argument('--vision-lr',type=float,default=0);ap.add_argument('--sort-boxes',action='store_true');ap.add_argument('--augment',action='store_true');ap.add_argument('--schema',default='legacy',choices=['legacy','categories_first','conditional']);ap.add_argument('--upscale',action='store_true');ap.add_argument('--all-data',action='store_true');ap.add_argument('--max-hours',type=float,default=3.7);a=ap.parse_args()
 rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local);device=torch.device('cuda',local)
 if world>1:dist.init_process_group('nccl')
 torch.manual_seed(a.seed+rank);random.seed(a.seed+rank);np.random.seed(a.seed+rank)
 p=AutoProcessor.from_pretrained(a.model);p.tokenizer.padding_side='right'
 model=AutoModelForImageTextToText.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa').to(device)
 model.config.use_cache=False
 if a.resume:model=PeftModel.from_pretrained(model,a.resume,is_trainable=True)
 else:model=get_peft_model(model,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','qkv','proj'],task_type='CAUSAL_LM'))
 model._save_vision=False
 if a.vision_lr>0 or (a.resume and (Path(a.resume)/'vision.pt').exists()):model.get_base_model().model.visual.float()
 if a.resume and (Path(a.resume)/'vision.pt').exists():
  model.get_base_model().model.visual.load_state_dict(torch.load(Path(a.resume)/'vision.pt',map_location='cpu',weights_only=False));model._save_vision=True
 if a.vision_lr>0:
  model.get_base_model().model.visual.float()
  for param in model.get_base_model().model.visual.parameters():param.requires_grad_(True)
  model._save_vision=True
 model.enable_input_require_grads()
 if rank==0:model.print_trainable_parameters()
 data=QwenData(p,size=a.size,all_data=a.all_data,upscale=a.upscale,schema=a.schema,sort_boxes=a.sort_boxes,augment=a.augment)
 if a.fine_only:
  from crop_model import FINE_CATEGORIES
  data.rows=[r for r in data.rows if any(t['category'] in FINE_CATEGORIES for t in r['targets'])]
 sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True) if world>1 else None
 loader=DataLoader(data,batch_size=a.batch,shuffle=sampler is None,sampler=sampler,num_workers=8,pin_memory=True,collate_fn=QwenCollator(p),persistent_workers=True)
 groups=[{'params':[v for n,v in model.named_parameters() if v.requires_grad and not (a.vision_lr>0 and '.visual.' in n and 'lora_' not in n)],'lr':a.lr}]
 if a.vision_lr>0:groups.append({'params':[v for n,v in model.named_parameters() if v.requires_grad and '.visual.' in n and 'lora_' not in n],'lr':a.vision_lr})
 base_lrs=[g['lr'] for g in groups];opt=torch.optim.AdamW(groups,weight_decay=.01)
 if world>1:model=DDP(model,device_ids=[local],find_unused_parameters=False)
 raw=model.module if world>1 else model
 start=time.time();step=0;total=math.ceil(len(loader)/a.accum)*a.epochs;losses=[];opt.zero_grad(set_to_none=True);model.train()
 for ep in range(a.epochs):
  if sampler:sampler.set_epoch(ep)
  for it,batch in enumerate(loader):
   batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
   with torch.autocast('cuda',dtype=torch.bfloat16):
    labels=batch.pop('labels')
    keep=torch.where((labels[:,1:]!=-100).any(dim=0))[0]
    outputs=model(**batch,logits_to_keep=keep,use_cache=False)
    selected_labels=labels[:,keep+1]
    loss=torch.nn.functional.cross_entropy(outputs.logits.float().reshape(-1,outputs.logits.shape[-1]),selected_labels.reshape(-1))/a.accum
   loss.backward();losses.append(loss.item()*a.accum)
   if (it+1)%a.accum==0 or it+1==len(loader):
    step+=1;mult=min(1,step/40)*(.1+.9*.5*(1+math.cos(math.pi*step/total)))
    for g,lr in zip(opt.param_groups,base_lrs):g['lr']=lr*mult
    torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.0);opt.step();opt.zero_grad(set_to_none=True)
    if rank==0 and (step%20==0 or step==1):print(json.dumps({'epoch':ep+1,'step':step,'loss':round(np.mean(losses[-40:]),4),'sec_per_step':round((time.time()-start)/step,3),'hours':round((time.time()-start)/3600,3),'mem_GB':round(torch.cuda.max_memory_allocated()/1e9,1)}),flush=True)
    if rank==0 and step%500==0:save_checkpoint(raw,BASE/'artifacts'/a.name,a)
    if a.steps and step>=a.steps:break
    if time.time()-start>a.max_hours*3600:break
  if rank==0:
   dest=BASE/'artifacts'/f'{a.name}_ep{ep+1}';save_checkpoint(raw,dest,a);save_checkpoint(raw,BASE/'artifacts'/a.name,a)
   print('SAVED',str(dest),flush=True)
  if world>1:dist.barrier()
  if a.steps and step>=a.steps:break
  if time.time()-start>a.max_hours*3600:break
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
