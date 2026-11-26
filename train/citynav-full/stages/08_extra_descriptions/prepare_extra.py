"""Recover additional provided object descriptions; all target labels are supplied annotations."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import json
import re
import numpy as np
import torch
from transformers import AutoModelForImageTextToText,AutoTokenizer
from common import normalize

def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata-only',action='store_true');a=p.parse_args()
    es=json.load(open('/app/data/train/episodes.json'));scenes=json.load(open('/app/data/train/scenes.json'));objects=json.load(open('/app/data/train/objects.json'))
    seen={(e['scene'],e['description'].strip().lower()) for e in es};extra=[];rng=np.random.default_rng(2026)
    for scene,objs in objects.items():
        for oid,obj in objs.items():
            for j,description in enumerate(obj['descriptions']):
                key=(scene,description.strip().lower())
                if key in seen:continue
                seen.add(key);bounds=scenes[scene]['bounds'];goal=obj['position']
                start=rng.uniform([bounds[0],bounds[1]],[bounds[2],bounds[3]])
                yaw=np.arctan2(goal[1]-start[1],goal[0]-start[0])+rng.normal(0,.7)
                names=[l['name'] for l in scenes[scene]['landmarks']]
                landmarks=[name for name in names if normalize(name) in normalize(description)]
                extra.append(dict(episode_id=f'extra_{scene}_{oid}_{j}',scene=scene,object_id=int(oid),description=description,target=obj['object_type'].lower(),landmarks=landmarks,surroundings=[],start_pose=[float(start[0]),float(start[1]),scenes[scene]['ground_level']+50,float(yaw)],goal=goal))
    json.dump(extra,open('/app/cache/extra_raw.json','w'));print('additional descriptions',len(extra),flush=True)
    if a.metadata_only:return
    torch.set_num_threads(4)
    path='/opt/checkpoints/hf/Qwen3-VL-2B-Instruct'
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();tok=AutoTokenizer.from_pretrained(path,padding_side='left')
    for i in range(0,len(extra),16):
        texts=[]
        for ep in extra[i:i+16]:
            names=[l['name'] for l in scenes[ep['scene']]['landmarks']]
            prompt=('Extract the target phrase, referenced named landmarks, and surrounding object phrases from this navigation instruction. '
                'The target is the one object the instruction identifies. Landmarks are named reference places; choose their exact names from the supplied list when appropriate. '
                'Surroundings are other unnamed things used to locate the target. Return only JSON with keys target (string), landmarks (list of strings), surroundings (list of strings).\n'
                'Available map landmarks: '+json.dumps(names)+'\nInstruction: '+ep['description'])
            texts.append(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True))
        x=tok(texts,padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():y=model.generate(**x,max_new_tokens=192,do_sample=False)
        replies=tok.batch_decode(y[:,x['input_ids'].shape[1]:],skip_special_tokens=True)
        for ep,reply in zip(extra[i:i+16],replies):
            try:
                m=re.search(r'\{.*?\}',reply,re.S);d=json.loads(m[0] if m else reply)
                if isinstance(d.get('target'),str) and d['target']:ep['target']=d['target']
                for key in ['landmarks','surroundings']:
                    if isinstance(d.get(key),list) and all(isinstance(s,str) for s in d[key]):ep[key]=d[key]
            except (ValueError,TypeError):pass
        if i%256==0:print(i,len(extra),flush=True);json.dump(extra,open('/app/cache/extra_episodes.json','w'))
    json.dump(extra,open('/app/cache/extra_episodes.json','w'))

if __name__=='__main__':main()
