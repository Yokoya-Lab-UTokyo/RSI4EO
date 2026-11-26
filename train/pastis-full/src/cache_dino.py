import os,json,time,argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from networks import DinoSeasonUNet
class Data(Dataset):
    def __init__(self,ids):self.ids=ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        return self.ids[i],torch.from_numpy(np.load(os.environ.get('PASTIS_CACHE','/app/cache')+'/season18/'+self.ids[i]+'.npy').astype(np.float32))
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1);ap.add_argument('--size',type=int,default=256);args=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    ids=sorted(json.load(open(os.environ.get('PASTIS_TRAIN','/app/data/train')+'/inputs/metadata.json')))[args.rank::args.world]
    out=Path(os.environ.get('PASTIS_CACHE','/app/cache')+'/dino'+(str(args.size) if args.size!=256 else ''));out.mkdir(exist_ok=True)
    ids=[i for i in ids if not (out/f'{i}.npy').exists()]
    dl=DataLoader(Data(ids),batch_size=2,num_workers=6,pin_memory=True)
    model=DinoSeasonUNet(bins=18,pretrained=False).cuda().eval();model.dino_size=args.size;start=time.monotonic()
    for j,(pids,x) in enumerate(dl):
        x=x.cuda(non_blocking=True);features=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for k in range(8):
                xx=x.flip(-1) if k>=4 else x
                xx=torch.rot90(xx,k%4,(-2,-1))
                features.append(model.extract(xx).half().cpu())
        f=torch.stack(features,1).numpy()
        for pid,ff in zip(pids,f):np.save(out/f'{pid}.npy',ff)
        if j%25==0:print(j*2,len(ids),round(time.monotonic()-start,1),flush=True)
    print('DONE',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
