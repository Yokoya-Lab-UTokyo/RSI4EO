import argparse,torch
from networks import build_model,load_weights
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('paths',nargs='+');args=ap.parse_args()
    weights=[torch.load(p,map_location='cpu',weights_only=False) for p in args.paths]
    ck=weights[0];state={}
    for k in ck['model']:
        tensors=[c['model'][k] for c in weights]
        state[k]=sum(t.float() for t in tensors)/len(tensors) if tensors[0].is_floating_point() else tensors[-1]
    ck['model']=state;ck['averaged_from']=args.paths;ck['score']=None
    torch.save(ck,args.out);print('Saved',args.out,flush=True)
