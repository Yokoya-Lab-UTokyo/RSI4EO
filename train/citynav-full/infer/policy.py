"""CityNav policy using a learned language-conditioned spatial density."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,'/opt/citynav')
from common import language_prompt,spatial_features,pixel_world
from encode_text import TextEncoder
from model import SpatialPrior,best_pixel

def load_prior(path,device='cuda'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    model=SpatialPrior(text_dim=checkpoint.get('text_dim',4096)).to(device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    return model

def run(env,weights='artifacts/prior.pt'):
    torch.set_num_threads(4)
    info=env.info();scenes=info['scenes'];encoder=TextEncoder();model=load_prior(weights)
    n=0;t0=time.time()
    while (batch:=env.next_batch(rgb_size=0,depth_size=0,gsam=False)) is not None:
        es=batch.episodes
        texts=encoder([language_prompt(e,scenes[e['scene']]) for e in es])
        features=[spatial_features(e,scenes[e['scene']]) for e in es]
        goals=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for k in range(0,len(es),64):
                b=torch.tensor(np.stack([x[0] for x in features[k:k+64]]),device='cuda')
                l=torch.tensor(np.stack([x[1] for x in features[k:k+64]]),device='cuda')
                txt=torch.tensor(texts[k:k+64],device='cuda')
                logits=model(b,l,txt).float()
                pix=best_pixel(logits,3.5).cpu().numpy()
                goals.extend([pixel_world(p,scenes[e['scene']]) for p,e in zip(pix,es[k:k+64])])
        while batch.active:
            actions=[]
            for k,i in enumerate(batch.active):
                pos=batch.obs['pose'][k,:2];g=goals[i]
                if np.linalg.norm(g-pos)<5 or batch.obs['step'][k]>=info['max_steps']:
                    actions.append({'stop':True})
                else:actions.append({'goal':g.tolist()})
            batch.step(actions)
        n+=len(es);print(json.dumps(dict(episodes=n,elapsed=round(time.time()-t0,1))),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--train-check',type=int,default=0);p.add_argument('--weights',default='artifacts/prior.pt');a=p.parse_args()
    if a.train_check:
        from citynav.local import LocalEnv
        env=LocalEnv('/app/data/train',limit=a.train_check,load_gsam=False);run(env,a.weights);print(json.dumps(env.results()[0],indent=2))
    else:
        from citynav.client import connect
        run(connect(a.input),a.weights)

if __name__=='__main__':main()
