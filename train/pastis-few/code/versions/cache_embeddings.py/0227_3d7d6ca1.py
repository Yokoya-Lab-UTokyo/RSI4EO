"""Cache neural features of supplied training inputs for a training-only graph."""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from networks import build_model


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=4)
    args=ap.parse_args();torch.set_num_threads(2);torch.backends.cudnn.benchmark=True
    device=f'cuda:{args.rank}';ck=torch.load(args.model,map_location='cpu',weights_only=False)
    model=build_model(ck['config']).to(device).eval();model.load_state_dict(ck['model'])
    meta=json.load(open('/app/data/train/inputs/metadata.json'));out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    paths=sorted(Path('/app/cache/raw').glob('*.npy'))[args.rank::args.world];started=time.time()
    for i,p in enumerate(paths,1):
        x=torch.tensor(np.load(p).astype(np.float32)[None],device=device)
        dates=torch.tensor([[(datetime.strptime(str(z),'%Y%m%d')-datetime(2018,9,1)).days for z in meta[p.stem]['dates']]],device=device,dtype=torch.float32)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            _,a=model(x,dates,return_features=True)
            _,b=model(x.flip(-1),dates,return_features=True)
        feat=(a.float()+b.float().flip(-1))*.5
        np.save(out/p.name,feat[0].cpu().numpy().astype(np.float16))
        if i%100==0 or i==len(paths):print('embeddings',args.rank,i,len(paths),round(time.time()-started,1),flush=True)


if __name__=='__main__':main()
