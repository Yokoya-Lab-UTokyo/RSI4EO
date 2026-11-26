"""Supervised Qwen3-VL adaptation on provided CityNav targets and synthetic observations."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import time
import json
import math
import glob
import numpy as np
import cv2
import torch
import torch.distributed as dist
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import LoraConfig,get_peft_model,PeftModel
from common import DEV_SCENES,pixel_world
from model import best_pixel
from vlm_data import sample_crop,VLM_PATH

class CropDataset(Dataset):
    def __init__(self,all_scenes=False,validation=False,repeat=1,overlay=False,rich=False):
        self.scenes=json.load(open('/app/data/train/scenes.json'));eps=json.load(open('/app/data/train/episodes.json'))
        self.items=[];self.epoch=0;self.repeat=repeat;self.overlay=overlay;self.rich=rich
        self.rgb={}
        for path in sorted(glob.glob('/app/cache/geometry_*.npz')):
            scene=os.path.basename(path)[len('geometry_'):-4]
            if validation and scene not in DEV_SCENES:continue
            if not validation and not all_scenes and scene in DEV_SCENES:continue
            self.rgb[scene]=cv2.cvtColor(cv2.imread('/app/data/train/scenes/'+scene+'/rgb.png'),cv2.COLOR_BGR2RGB)
            ids=np.load(path)['ids'];pr=np.load(path.replace('geometry_','prior_').replace('.npz','.npy'))
            with torch.no_grad():pix=best_pixel(torch.from_numpy(pr).float(),3.5).numpy()
            self.items.extend([(eps[idx],pixel_world(p,self.scenes[scene])) for idx,p in zip(ids,pix)])
        if validation:self.items=self.items[::8]
    def __len__(self):return len(self.items)*self.repeat
    def __getitem__(self,i):
        ep,prior=self.items[i%len(self.items)];rng=np.random.default_rng(1729+i+self.epoch*100003)
        return sample_crop(ep,self.scenes[ep['scene']],self.rgb[ep['scene']],prior,rng,mode='global' if rng.random()<.15 else 'local',overlay=self.overlay,rich=self.rich)

class Collator:
    def __init__(self,processor):self.p=processor
    def __call__(self,items):
        texts=[];prompts=[];imgs=[]
        for image,prompt,answer in items:
            msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
            start=self.p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            texts.append(start+answer+'<|im_end|>');prompts.append(start);imgs.append(image)
        x=self.p(text=texts,images=imgs,return_tensors='pt',padding=True)
        # Locate the last assistant header, then train only the answer tokens.
        labels=x['input_ids'].clone();header=self.p.tokenizer.encode('<|im_start|>assistant\n',add_special_tokens=False)
        for i,ids in enumerate(x['input_ids']):
            row=ids.tolist();start=0
            for j in range(len(row)-len(header)+1):
                if row[j:j+len(header)]==header:start=j+len(header)
            labels[i,:start]=-100
        labels[x['attention_mask']==0]=-100;x['labels']=labels
        return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=2);p.add_argument('--workers',type=int,default=4);p.add_argument('--all',action='store_true');p.add_argument('--name',default='vlm4_disjoint');p.add_argument('--lr',type=float,default=.0001);p.add_argument('--steps',type=int,default=0);p.add_argument('--model',default=VLM_PATH);p.add_argument('--overlay',action='store_true');p.add_argument('--vision-lora',action='store_true');p.add_argument('--resume');a=p.parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.set_num_threads(4);torch.cuda.set_device(local);torch.manual_seed(100+rank);np.random.seed(100+rank);cv2.setNumThreads(1)
    if world>1:dist.init_process_group('nccl')
    proc=AutoProcessor.from_pretrained(a.model);proc.tokenizer.padding_side='right'
    model=AutoModelForImageTextToText.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa')
    modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']+(['qkv','proj','linear_fc1','linear_fc2'] if a.vision_lora else [])
    config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=modules,bias='none',task_type='CAUSAL_LM')
    model=PeftModel.from_pretrained(model,a.resume,is_trainable=True) if a.resume else get_peft_model(model,config)
    model=model.cuda();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
    if rank==0:model.print_trainable_parameters()
    ds=CropDataset(all_scenes=a.all,overlay=a.overlay);sampler=DistributedSampler(ds,world,rank,shuffle=True) if world>1 else None
    loader=DataLoader(ds,batch_size=a.batch,sampler=sampler,shuffle=sampler is None,num_workers=a.workers,collate_fn=Collator(proc),pin_memory=True)
    val=CropDataset(validation=True,overlay=a.overlay);vloader=DataLoader(val,batch_size=a.batch,num_workers=2,collate_fn=Collator(proc)) if rank==0 else None
    opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=a.lr,weight_decay=.01)
    network=DDP(model,device_ids=[local],find_unused_parameters=False) if world>1 else model
    steps=math.ceil(len(loader)/a.accum)*a.epochs;step=0;start=time.time();opt.zero_grad(set_to_none=True)
    for epoch in range(a.epochs):
        ds.epoch=epoch
        if sampler:sampler.set_epoch(epoch)
        network.train();losses=[]
        for i,x in enumerate(loader):
            x={k:v.cuda(non_blocking=True) for k,v in x.items()}
            out=network(**x,use_cache=False);loss=out.loss/a.accum;loss.backward();losses.append(loss.item()*a.accum)
            if (i+1)%a.accum==0 or i==len(loader)-1:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                rate=min(1.,(step+1)/30)*(.2+.8*.5*(1+math.cos(math.pi*step/max(steps,1))))
                for group in opt.param_groups:group['lr']=a.lr*rate
                opt.step();opt.zero_grad(set_to_none=True);step+=1
                if rank==0 and step%10==0:print(json.dumps(dict(epoch=epoch,step=step,loss=np.mean(losses[-20:]),elapsed=time.time()-start)),flush=True)
                if a.steps and step>=a.steps:break
        if world>1:dist.barrier()
        if rank==0:
            model.save_pretrained('artifacts/'+a.name+'_epoch'+str(epoch));model.save_pretrained('artifacts/'+a.name)
            config=dict(model=a.model,overlay=a.overlay,vision_lora=a.vision_lora)
            for directory in ['artifacts/'+a.name,'artifacts/'+a.name+'_epoch'+str(epoch)]:json.dump(config,open(directory+'/nav_config.json','w'))
            model.eval();losses=[]
            with torch.no_grad():
                for x in vloader:
                    x={k:v.cuda() for k,v in x.items()};losses.append(model(**x,use_cache=False).loss.item())
            print(json.dumps(dict(epoch=epoch,validation_loss=np.mean(losses))),flush=True)
        if world>1:dist.barrier()
        if a.steps and step>=a.steps:break
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
