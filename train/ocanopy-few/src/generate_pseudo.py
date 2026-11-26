"""Create teacher pseudo heights and disagreement on unlabelled training images only."""
import argparse,json,os,time,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,torch,rasterio
import torch.nn.functional as F
from torch.utils.data import DataLoader
from infer_canopy import Images,load_model,write_png,predict_member
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',default='/app/pseudo');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--batch',type=int,default=6);ap.add_argument('--device',type=int);args=ap.parse_args()
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.cuda.set_device(args.rank if args.device is None else args.device)
 torch.manual_seed(int(os.environ.get('TRAIN_SEED','20261124')))
 if os.environ.get('CANOPY_CUDNN_DETERMINISTIC','1')=='1':torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 cfg=json.loads(Path(args.config).read_text());models=[load_model(s,'cuda') for s in cfg['models']]
 labelled={p.stem for p in Path('/app/data/train/heights').glob('*.png')}
 files=sorted(p for p in Path('/app/data/train/images').glob('*.tif') if p.stem not in labelled)
 if args.limit:
  rng=np.random.default_rng(2027);files=[files[i] for i in sorted(rng.choice(len(files),min(args.limit,len(files)),replace=False))]
 files=files[args.rank::args.world]
 out=Path(args.output);(out/'heights').mkdir(exist_ok=True,parents=True);(out/'uncertainty').mkdir(exist_ok=True,parents=True)
 files=[f for f in files if not ((out/'uncertainty'/(f.stem+'.png')).exists() and (out/'heights'/(f.stem+'.png')).exists())]
 dl=DataLoader(Images(files),batch_size=args.batch,num_workers=6,pin_memory=True,persistent_workers=True)
 start=time.time();done=0
 with ThreadPoolExecutor(6) as writers:
  pending=[]
  for x,names in dl:
   x=F.pad(x.cuda(non_blocking=True).float()/255.,(0,5,0,5),mode='reflect');pred=[]
   for model,spec in zip(models,cfg['models']):
    pred.append(predict_member(model,x,spec,cfg))
   pred=torch.stack(pred);ww=x.new_tensor([s.get('weight',1) for s in cfg['models']]);ww=ww/ww.sum()
   # Use inference's weighted accumulation order; GPU kernels may vary at encoding ties.
   mu=torch.zeros_like(pred[0]);total_weight=sum(s.get('weight',1) for s in cfg['models'])
   for member,spec in zip(pred,cfg['models']):mu.add_(member,alpha=spec.get('weight',1)/total_weight)
   std=((pred-mu[None]).square()*ww[:,None,None,None]).sum(0).sqrt()[:,:667,:667]*abs(cfg.get('scale',1))
   mu=(mu[:,:667,:667]*cfg.get('scale',1)+cfg.get('bias',0)).clamp(0,60)
   heights=(mu*10).round().to(torch.int16).cpu().numpy().astype(np.uint16)
   unc=(std*16).round().clamp(0,255).to(torch.uint8).cpu().numpy()
   for t,h,u in zip(names,heights,unc):
    pending.append(writers.submit(write_png,out/'heights'/(t+'.png'),h))
    pending.append(writers.submit(write_png,out/'uncertainty'/(t+'.png'),u))
   if len(pending)>96:
    for f in pending:f.result()
    pending=[]
   done+=len(names)
   if done%500< len(names):print(args.rank,done,'/',len(files),'in',round(time.time()-start,1),'seconds',flush=True)
  for f in pending:f.result()
 print('Finished',args.rank,done,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
