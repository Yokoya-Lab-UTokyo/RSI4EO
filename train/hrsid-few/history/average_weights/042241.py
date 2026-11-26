import argparse,torch
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('weights',nargs='+');a=p.parse_args();cks=[torch.load(p,map_location='cpu',weights_only=False) for p in a.weights];base=cks[-1];state={}
for k,v in base['model'].items():
    if v.is_floating_point():state[k]=torch.stack([ck['model'][k].float() for ck in cks]).mean(0).to(v.dtype)
    else:state[k]=v
out={'model':state,'args':base.get('args',{}),'averaged_checkpoints':a.weights};torch.save(out,a.out);print(a.out)
