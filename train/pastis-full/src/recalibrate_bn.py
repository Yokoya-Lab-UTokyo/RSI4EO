"""Recompute batch-normalization statistics on the training inputs."""
import copy,argparse,torch,os
from pathlib import Path
from torch.utils.data import DataLoader
from temporal_data import TemporalDataset
from train_temporal import get_split
from networks import build_model,load_weights
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('checkpoint');ap.add_argument('--out',required=True);ap.add_argument('--full',action='store_true');ap.add_argument('--fold',type=int,default=-1);ap.add_argument('--split-seed',type=int,default=123);args=ap.parse_args()
 torch.set_num_threads(3);torch.manual_seed(4919);deterministic=os.environ.get('PASTIS_CUDNN_DETERMINISTIC','1')=='1';torch.backends.cudnn.benchmark=not deterministic;torch.backends.cudnn.deterministic=deterministic
 ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False);model=build_model(ck['config']);load_weights(model,ck['model']);model.cuda().eval()
 count=0
 for m in model.modules():
  if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.train();m.reset_running_stats();m.momentum=None;count+=1
  if isinstance(m,torch.nn.modules.dropout._DropoutNd):m.eval()
 if not count:raise ValueError('No batch-normalization layers')
 tr,va=get_split(args.split_seed,fold=args.fold);tr=sorted(tr+va) if args.full else tr
 dl=DataLoader(TemporalDataset(os.environ.get('PASTIS_TRAIN','/app/data/train'),tr,kind=ck['config']['kind'],dates=32),batch_size=8,num_workers=6,pin_memory=True,shuffle=True,generator=torch.Generator().manual_seed(4919))
 for step,batch in enumerate(dl):
  x,d,t,y=batch[:4]
  extra={'features':batch[4].cuda()} if len(batch)>4 else {}
  with torch.autocast('cuda',dtype=torch.bfloat16):model(x.cuda(),d.cuda(),t.cuda(),**extra)
  if step%50==0:print(step,len(dl),flush=True)
 ck['model']={k:v.cpu() for k,v in model.state_dict().items()};ck['batchnorm_recalibrated']=True
 torch.save(ck,args.out+'.tmp');os.replace(args.out+'.tmp',args.out)
if __name__=='__main__':main()
