import argparse,time,json
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from dino_model import build_seg
from inference_utils import masks_to_instances,write_predictions

def transform(x,k):
    if k>=4:x=x.flip(-1)
    return torch.rot90(x,k%4,(-2,-1))
def untransform(x,k):
    x=torch.rot90(x,-k%4,(-2,-1))
    return x.flip(-1) if k>=4 else x

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--weights',nargs='+',default=['weights/seg_r34.pt']);ap.add_argument('--scales',nargs='+',type=float,default=[1]);ap.add_argument('--tta',type=int,default=4);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--save-probs');ap.add_argument('--arch',default='r34');ap.add_argument('--split',type=float,default=0.);args=ap.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    models=[]
    for weight in args.weights:
        ck=torch.load(weight,map_location='cpu',weights_only=False);arch=ck.get('args',{}).get('arch',args.arch)
        model=build_seg(False,arch);model.load_state_dict(ck.get('model',ck),strict=False);models.append(model.cuda().eval())
    paths=sorted(Path(args.input).glob('*.jpg'))[args.shard::args.shards];Path(args.output).mkdir(parents=True,exist_ok=True)
    if args.save_probs:Path(args.save_probs).mkdir(parents=True,exist_ok=True)
    start=time.time()
    for i,path in enumerate(paths):
        im=cv2.imread(str(path));h,w=im.shape[:2];x=torch.from_numpy(im.transpose(2,0,1).copy()).cuda().float()[None]/255
        total=torch.zeros((1,2,h,w),device='cuda');count=0
        for model in models:
            for scale in args.scales:
                hh=round(h*scale/32)*32;ww=round(w*scale/32)*32
                xx=F.interpolate(x,(hh,ww),mode='bilinear',align_corners=False) if (hh,ww)!=(h,w) else x
                for k in range(args.tta):
                    with torch.autocast('cuda',dtype=torch.bfloat16):p=model(transform(xx,k)).float().sigmoid()
                    p=untransform(p,k)
                    if p.shape[-2:]!=(h,w):p=F.interpolate(p,(h,w),mode='bilinear',align_corners=False)
                    total+=p;count+=1
        prob=(total[0]/count).cpu().numpy()
        if args.save_probs:np.savez_compressed(Path(args.save_probs)/(path.stem+'.npz'),prob=prob.astype(np.float16))
        if args.split>0:
            from split_instances import split_instances
            inst=split_instances(prob[0],prob[1],threshold=args.threshold,core_threshold=args.split)
        else:inst=masks_to_instances(prob[0],prob[1],threshold=args.threshold)
        write_predictions(Path(args.output)/(path.stem+'.json'),inst)
        if (i+1)%25==0:print(f'seg shard {args.shard}: {i+1}/{len(paths)} {time.time()-start:.1f}s',flush=True)
    print(f'seg shard {args.shard}: wrote {len(paths)} files in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
