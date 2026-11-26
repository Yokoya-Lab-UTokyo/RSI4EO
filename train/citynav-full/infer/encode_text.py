"""Frozen offline language features; at inference only the current batch is encoded."""
import argparse
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import json
import time
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from common import language_prompt

PATH='/opt/checkpoints/hf/Qwen3-VL-2B-Instruct'

class TextEncoder:
    def __init__(self,device='cuda',path=PATH):
        self.device=device
        whole=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa')
        self.model=whole.model.language_model.to(device).eval()
        self.tokenizer=AutoTokenizer.from_pretrained(path,padding_side='left')
        self.dim=self.model.config.hidden_size*2
        del whole
    @torch.inference_mode()
    def __call__(self,texts,bs=32):
        result=[]
        for i in range(0,len(texts),bs):
            x=self.tokenizer(texts[i:i+bs],padding=True,truncation=True,max_length=384,return_tensors='pt').to(self.device)
            h=self.model(**x,use_cache=False).last_hidden_state.float()
            mask=x['attention_mask'].float()[...,None]
            v=torch.cat([h[:,-1],(h*mask).sum(1)/mask.sum(1)],-1)
            result.append(v.cpu().numpy())
        return np.concatenate(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--episodes',default='/app/data/train/episodes.json');p.add_argument('--cache',default='/app/cache');p.add_argument('--model',default=PATH);a=p.parse_args();os.makedirs(a.cache,exist_ok=True)
    torch.set_num_threads(4)
    es=json.load(open(a.episodes));sc=json.load(open('/app/data/train/scenes.json'))
    ids=np.arange(len(es))[a.shard::a.shards]
    encoder=TextEncoder(path=a.model);out=np.zeros((len(ids),encoder.dim),np.float16);t=time.time()
    for i in range(0,len(ids),64):
        texts=[language_prompt(es[k],sc[es[k]['scene']]) for k in ids[i:i+64]]
        out[i:i+64]=encoder(texts,bs=32)
        if i%512==0:print(a.shard,i,len(ids),round(time.time()-t,1),flush=True)
    np.savez(a.cache+'/text_%d.npz'%a.shard,ids=ids,features=out)

if __name__=='__main__':main()
