"""Average compatible neural checkpoints descended from the same initialization."""
import argparse
from pathlib import Path
import torch

p=argparse.ArgumentParser()
p.add_argument('--out',required=True)
p.add_argument('--weights',nargs='+',type=float,required=True)
p.add_argument('checkpoints',nargs='+')
a=p.parse_args()
if len(a.weights)!=len(a.checkpoints) or min(a.weights)<0 or sum(a.weights)<=0:
    raise ValueError('Supply one nonnegative weight per checkpoint')
merged=None;reference=None
for path,weight in zip(a.checkpoints,a.weights):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if reference is None:
        reference=ck
        merged={k:v.clone() for k,v in ck['model'].items()}
        for key,value in merged.items():
            if value.is_floating_point():merged[key]=value.float().mul_(weight/sum(a.weights))
    else:
        if ck['config']!=reference['config'] or ck['model'].keys()!=merged.keys():
            raise ValueError('Architecture/configuration mismatch')
        for key,value in ck['model'].items():
            if value.shape!=merged[key].shape:raise ValueError(key)
            if value.is_floating_point():merged[key].add_(value.float(),alpha=weight/sum(a.weights))
            elif not torch.equal(value,merged[key]):raise ValueError('Different integer buffer: '+key)
reference['model']=merged
reference['averaging']={'sources':a.checkpoints,'weights':a.weights}
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
torch.save(reference,a.out)
print(a.out,flush=True)
