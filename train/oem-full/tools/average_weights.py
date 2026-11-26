"""Average checkpoints from a shared training trajectory."""
import argparse
from pathlib import Path
import torch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',nargs='+',required=True)
    ap.add_argument('--weights',nargs='+',type=float,required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    assert len(args.inputs)==len(args.weights) and sum(args.weights)>0
    torch.set_num_threads(6)
    states=[torch.load(p,map_location='cpu',weights_only=False,mmap=True) for p in args.inputs]
    assert all(s['config']==states[0]['config'] for s in states)
    assert all(s['model'].keys()==states[0]['model'].keys() for s in states)
    model={}
    for key,reference in states[0]['model'].items():
        if reference.is_floating_point():
            value=sum(s['model'][key].float()*w for s,w in zip(states,args.weights))/sum(args.weights)
            assert torch.isfinite(value).all(), key
            model[key]=value.to(reference.dtype)
        else:
            model[key]=states[-1]['model'][key].clone()
    # Preserve training-data provenance so averaged full-data checkpoints cannot
    # accidentally pass the independent-holdout inference guard.
    provenance = dict(states[0].get('args', {}))
    provenance['all_data'] = any(s.get('args', {}).get('all_data') is not False for s in states)
    result={'model':model,'config':states[0]['config'],'averaged_from':args.inputs,
            'averaging_weights':args.weights,'local_miou':None,'args':provenance,
            'step':max(s.get('step', 0) for s in states)}
    torch.save(result,args.output)
    print(f'Wrote averaged checkpoint {args.output}.')


if __name__=='__main__':main()
