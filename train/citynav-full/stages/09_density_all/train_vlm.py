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
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import LoraConfig,get_peft_model,PeftModel,set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from common import DEV_SCENES,pixel_world,match_landmarks
from model import best_pixel
from vlm_data import sample_crop,VLM_PATH,reflect_sample

class CropDataset(Dataset):
    def __init__(self,all_scenes=False,validation=False,repeat=1,overlay=False,rich=False,extra=None,multiscale=False,global_prob=.15,map_only=False,image_size=640,reflect=False):
        self.scenes=json.load(open('/app/data/train/scenes.json'));eps=json.load(open('/app/data/train/episodes.json'))
        self.items=[];self.epoch=0;self.repeat=repeat;self.overlay=overlay;self.rich=rich;self.multiscale=multiscale;self.global_prob=global_prob
        self.map_only=map_only
        self.image_size=image_size
        self.reflect=reflect and not validation
        self.rgb={}
        for path in sorted(glob.glob('/app/cache/geometry_*.npz')):
            scene=os.path.basename(path)[len('geometry_'):-4]
            if validation and scene not in DEV_SCENES:continue
            if not validation and not all_scenes and scene in DEV_SCENES:continue
            self.rgb[scene]=cv2.cvtColor(cv2.imread('/app/data/train/scenes/'+scene+'/rgb.png'),cv2.COLOR_BGR2RGB)
            ids=np.load(path)['ids'];pr=np.load(path.replace('geometry_','prior_').replace('.npz','.npy'))
            with torch.no_grad():pix=best_pixel(torch.from_numpy(pr).float(),3.5).numpy()
            self.items.extend([(eps[idx],pixel_world(p,self.scenes[scene])) for idx,p in zip(ids,pix)])
        if extra and not validation:
            for ep in json.load(open(extra)):
                scene=ep['scene']
                if not all_scenes and scene in DEV_SCENES:continue
                lm=match_landmarks(ep,self.scenes[scene]);bounds=self.scenes[scene]['bounds']
                prior=np.mean([np.mean(x['contour'],axis=0) for x in lm],axis=0) if lm else np.array([(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2])
                ep['_auxiliary']=True;self.items.append((ep,prior))
        if validation:self.items=self.items[::8]
    def __len__(self):return len(self.items)*self.repeat
    def __getitem__(self,i):
        ep,prior=self.items[i%len(self.items)];rng=np.random.default_rng(1729+i+self.epoch*100003)
        if self.map_only:
            from map_prompt import map_input,map_target
            image,prompt=map_input(ep,self.scenes[ep['scene']]);return image,prompt,map_target(ep,self.scenes[ep['scene']])
        global_view=rng.random()<self.global_prob and not ep.get('_auxiliary',False)
        sample=sample_crop(ep,self.scenes[ep['scene']],self.rgb[ep['scene']],prior,rng,mode='global' if global_view else 'local',overlay=self.overlay,rich=self.rich,multiscale=self.multiscale,image_size=self.image_size)
        if self.reflect:sample=reflect_sample(*sample,horizontal=rng.random()<.5,vertical=rng.random()<.5)
        return sample

class Collator:
    def __init__(self,processor,quantize=0):self.p=processor;self.quantize=quantize
    def __call__(self,items):
        texts=[];prompts=[];imgs=[]
        for image,prompt,answer in items:
            if self.quantize:
                value=json.loads(answer);value['point']=[int(round(v/self.quantize)*self.quantize) for v in value['point']];answer=json.dumps(value,separators=(',',':'))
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

class MixedFlightDataset(Dataset):
    def __init__(self,synthetic,directory,all_scenes=False):
        self.synthetic=synthetic;self.directory=directory;self.records=[]
        for d in directory.split(','):
            with open(d+'/samples.jsonl') as f:
                for line in f:
                    record=json.loads(line);record['_directory']=d
                    if all_scenes or record['scene'] not in DEV_SCENES:self.records.append(record)
        self.epoch=0
    def __len__(self):return len(self.synthetic)+len(self.records)
    def __getitem__(self,i):
        if i<len(self.synthetic):
            self.synthetic.epoch=self.epoch;return self.synthetic[i]
        record=self.records[i-len(self.synthetic)]
        return Image.open(record['_directory']+'/'+record['image']).convert('RGB'),record['prompt'],record['answer']

def supervised_loss(network,x):
    # Compute vocabulary logits only at positions that supervise an answer token.
    labels=x['labels'];positions=(labels[:,1:]!=-100).any(0).nonzero().flatten()
    inputs={k:v for k,v in x.items() if k!='labels'}
    outputs=network(**inputs,use_cache=False,logits_to_keep=positions)
    target=labels[:,1:][:,positions]
    return torch.nn.functional.cross_entropy(outputs.logits.float().reshape(-1,outputs.logits.shape[-1]),target.reshape(-1),ignore_index=-100)

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=2);p.add_argument('--workers',type=int,default=4);p.add_argument('--all',action='store_true');p.add_argument('--name',default='vlm4_disjoint');p.add_argument('--lr',type=float,default=.0001);p.add_argument('--steps',type=int,default=0);p.add_argument('--model',default=VLM_PATH);p.add_argument('--overlay',action='store_true');p.add_argument('--vision-lora',action='store_true');p.add_argument('--resume');p.add_argument('--extra');p.add_argument('--rich-map',action='store_true');p.add_argument('--multiscale',action='store_true');p.add_argument('--global-prob',type=float,default=.15);p.add_argument('--epoch-offset',type=int,default=0);p.add_argument('--map-only',action='store_true');p.add_argument('--flight-data');p.add_argument('--quantize',type=int,default=0);p.add_argument('--save-every',type=int,default=0);p.add_argument('--image-size',type=int,default=640);p.add_argument('--reflect',action='store_true');a=p.parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.set_num_threads(4);torch.cuda.set_device(local);torch.manual_seed(100+rank);np.random.seed(100+rank);cv2.setNumThreads(1)
    if world>1:dist.init_process_group('nccl')
    proc=AutoProcessor.from_pretrained(a.model);proc.tokenizer.padding_side='left'
    model=AutoModelForImageTextToText.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa')
    modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']+(['qkv','proj','linear_fc1','linear_fc2'] if a.vision_lora else [])
    config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=modules,bias='none',task_type='CAUSAL_LM')
    if a.resume and a.vision_lora:
        saved=json.load(open(a.resume+'/adapter_config.json'))
        if 'qkv' not in saved['target_modules']:
            model=get_peft_model(model,config);set_peft_model_state_dict(model,load_peft_weights(a.resume,device='cpu'))
        else:model=PeftModel.from_pretrained(model,a.resume,is_trainable=True)
    else:model=PeftModel.from_pretrained(model,a.resume,is_trainable=True) if a.resume else get_peft_model(model,config)
    model=model.cuda();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
    if rank==0:model.print_trainable_parameters()
    ds=CropDataset(all_scenes=a.all,overlay=a.overlay,extra=a.extra,rich=a.rich_map,multiscale=a.multiscale,global_prob=a.global_prob,map_only=a.map_only,image_size=a.image_size,reflect=a.reflect)
    if a.flight_data:ds=MixedFlightDataset(ds,a.flight_data,all_scenes=a.all)
    sampler=DistributedSampler(ds,world,rank,shuffle=True) if world>1 else None
    loader=DataLoader(ds,batch_size=a.batch,sampler=sampler,shuffle=sampler is None,num_workers=a.workers,collate_fn=Collator(proc,a.quantize),pin_memory=True)
    val=CropDataset(validation=True,overlay=a.overlay,rich=a.rich_map,map_only=a.map_only,image_size=a.image_size);vloader=DataLoader(val,batch_size=a.batch,num_workers=2,collate_fn=Collator(proc,a.quantize)) if rank==0 else None
    opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=a.lr,weight_decay=.01)
    network=DDP(model,device_ids=[local],find_unused_parameters=False) if world>1 else model
    steps=math.ceil(len(loader)/a.accum)*a.epochs;step=0;start=time.time();opt.zero_grad(set_to_none=True)
    for epoch in range(a.epochs):
        ds.epoch=epoch+a.epoch_offset
        if sampler:sampler.set_epoch(epoch)
        network.train();losses=[]
        for i,x in enumerate(loader):
            x={k:v.cuda(non_blocking=True) for k,v in x.items()}
            loss=supervised_loss(network,x)/a.accum;loss.backward();losses.append(loss.item()*a.accum)
            if (i+1)%a.accum==0 or i==len(loader)-1:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                rate=min(1.,(step+1)/30)*(.2+.8*.5*(1+math.cos(math.pi*step/max(steps,1))))
                for group in opt.param_groups:group['lr']=a.lr*rate
                opt.step();opt.zero_grad(set_to_none=True);step+=1
                if rank==0 and step%10==0:print(json.dumps(dict(epoch=epoch,step=step,loss=np.mean(losses[-20:]),elapsed=time.time()-start)),flush=True)
                if a.save_every and step%a.save_every==0:
                    if world>1:dist.barrier()
                    if rank==0:
                        directory='artifacts/'+a.name+'_step'+str(step);model.save_pretrained(directory)
                        json.dump(dict(model=a.model,overlay=a.overlay,vision_lora=a.vision_lora,rich=a.rich_map,multiscale=a.multiscale,extra=bool(a.extra),n_train=len(ds),map_only=a.map_only,quantize=a.quantize,image_size=a.image_size),open(directory+'/nav_config.json','w'))
                    if world>1:dist.barrier()
                if a.steps and step>=a.steps:break
        if world>1:dist.barrier()
        if rank==0:
            model.save_pretrained('artifacts/'+a.name+'_epoch'+str(epoch));model.save_pretrained('artifacts/'+a.name)
            config=dict(model=a.model,overlay=a.overlay,vision_lora=a.vision_lora,rich=a.rich_map,multiscale=a.multiscale,extra=bool(a.extra),n_train=len(ds),map_only=a.map_only,quantize=a.quantize,image_size=a.image_size)
            for directory in ['artifacts/'+a.name,'artifacts/'+a.name+'_epoch'+str(epoch)]:json.dump(config,open(directory+'/nav_config.json','w'))
            model.eval();losses=[]
            with torch.no_grad():
                for x in vloader:
                    x={k:v.cuda() for k,v in x.items()};losses.append(supervised_loss(model,x).item())
            print(json.dumps(dict(epoch=epoch,validation_loss=np.mean(losses))),flush=True)
        if world>1:dist.barrier()
        if a.steps and step>=a.steps:break
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
