import argparse,time,json
from pathlib import Path
import cv2,numpy as np,torch
from det_model import build_detector
from inference_utils import encode,write_predictions

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--weights',default='weights/det_r50.pt');ap.add_argument('--size',type=int,default=1000);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--score',type=float,default=.025);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--batch',type=int,default=4);args=ap.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    ck=torch.load(args.weights,map_location='cpu',weights_only=False);model=build_detector(False,args.size,ck.get('args',{}).get('arch','r50'));model.load_state_dict(ck.get('model',ck));model.roi_heads.score_thresh=args.score;model.cuda().eval()
    paths=sorted(Path(args.input).glob('*.jpg'))[args.shard::args.shards];Path(args.output).mkdir(parents=True,exist_ok=True);start=time.time()
    for i in range(0,len(paths),args.batch):
        chunk=paths[i:i+args.batch];images=[torch.from_numpy(cv2.imread(str(p)).transpose(2,0,1).copy()).cuda().float()/255 for p in chunk]
        with torch.autocast('cuda',dtype=torch.bfloat16):results=model(images)
        for path,res in zip(chunk,results):
            masks=(res['masks'][:,0]>args.threshold).cpu().numpy();scores=res['scores'].float().cpu().numpy()
            instances=[{'score':float(s),'rle':encode(m)} for m,s in zip(masks,scores) if m.sum()>5]
            write_predictions(Path(args.output)/(path.stem+'.json'),instances)
        if (i//args.batch+1)%10==0:print(f'det shard {args.shard}: {i+len(chunk)}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    print(f'det shard {args.shard}: wrote {len(paths)} files in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
