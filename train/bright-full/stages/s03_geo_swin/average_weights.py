"""Average compatible trained neural-network checkpoints."""
import argparse,torch
from pathlib import Path

ap=argparse.ArgumentParser();ap.add_argument('paths',nargs='+');ap.add_argument('--out',required=True);args=ap.parse_args()
torch.set_num_threads(3)
checkpoints=[torch.load(p,map_location='cpu',weights_only=False,mmap=True) for p in args.paths]
base=checkpoints[0];keys=base['model'].keys()
for c in checkpoints[1:]:
    if c['config']!=base['config'] or c['model'].keys()!=keys:raise ValueError('Averaging requires matching model configurations and state keys')
state={}
for name,value in base['model'].items():
    if value.is_floating_point():
        average=value.clone()
        for index,c in enumerate(checkpoints[1:],2):average.lerp_(c['model'][name],1/index)
        state[name]=average
    else:state[name]=checkpoints[-1]['model'][name].clone()
result={'model':state,'config':base['config'],'averaged_sources':args.paths,'averaged_steps':[c.get('step') for c in checkpoints]}
Path(args.out).parent.mkdir(exist_ok=True,parents=True);torch.save(result,args.out)
print('Saved',args.out,'from steps',result['averaged_steps'],flush=True)
