"""Train original-pixel boundary correction using provided training labels only."""
import argparse,json,math,os,random,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,RandomSampler
from train_refiner import CropDataset,read_gray
from refiner import build_refiner,crop_geometry,crop_patch,make_input
from pixel_refiner import PixelRefiner,pixel_input

class PixelDataset(CropDataset):
    def __init__(self,*args,raw_input=False,**kwargs):
        super().__init__(*args,**kwargs);self.raw_input=raw_input
    def __getitem__(self,index):
        rng=np.random.default_rng() if self.train else np.random.default_rng(index+14511)
        image_id,gtbox,mask=self.items[index];gray=read_gray('/app/data/train/images/'+self.images[image_id]['file_name'])
        if self.train and self.raw_input and rng.random()<.6:
            gamma=rng.uniform(.8,1.25);gain=rng.uniform(.85,1.15)
            lut=np.clip((np.arange(256)/255.)**gamma*255*gain,0,255).astype(np.uint8);gray=cv2.LUT(gray,lut)
        wh=gtbox[2:]-gtbox[:2];center=(gtbox[:2]+gtbox[2:])/2
        negative=self.train and rng.random()<.1
        if negative:
            center=rng.uniform([0,0],[gray.shape[1],gray.shape[0]])
            near=np.maximum(np.minimum(self.allboxes[image_id][:,2:],center+wh*.7)-np.maximum(self.allboxes[image_id][:,:2],center-wh*.7),0)
            if (near.prod(1)>0).any():negative=False;center=(gtbox[:2]+gtbox[2:])/2
        center+=rng.normal(0,.1 if self.train else .055,2)*np.maximum(wh,8)
        wh=wh*np.exp(rng.normal(0,.13 if self.train else .07,2));box=np.r_[center-wh/2,center+wh/2]
        crop=crop_geometry(box,margin=rng.uniform(1.45,1.95) if self.train else 1.65,min_side=self.min_side)
        patch,prompt,_,crop=crop_patch(gray,box,crop,size=self.size)
        n=128;origin=np.round(center-n/2).astype(int)
        native=pixel_input(gray,box,origin,(n,n),raw=self.raw_input)
        px=origin[0]+np.arange(n);py=origin[1]+np.arange(n)
        xx,yy=np.meshgrid(px,py);target=np.zeros((n,n),np.float32)
        if not negative:
            inside=(xx>=gtbox[0])&(xx<gtbox[2])&(yy>=gtbox[1])&(yy<gtbox[3])
            target[inside]=mask[yy[inside]-int(gtbox[1]),xx[inside]-int(gtbox[0])]
        side=crop[2]-crop[0]
        grid=np.stack([2*(xx+1.-crop[0])/side-1,2*(yy+1.-crop[1])/side-1],-1).astype(np.float32)
        if self.train:
            k=int(rng.integers(4));flip=rng.random()<.5
            patch,prompt=[np.rot90(z,k) for z in (patch,prompt)]
            native=np.rot90(native,k,axes=(-2,-1));target=np.rot90(target,k);grid=np.rot90(grid,k)
            for _ in range(k):grid=np.stack([grid[...,1],-grid[...,0]],-1)
            if flip:
                patch,prompt=patch[:,::-1],prompt[:,::-1];native=native[:,:,::-1];target=target[:,::-1];grid=grid[:,::-1].copy();grid[...,0]*=-1
        return tuple(torch.from_numpy(np.ascontiguousarray(z)) for z in (make_input(patch,prompt),native,grid,target[None]))

@torch.no_grad()
def teacher_probability(base,x,tta=False):
    predictions=[]
    for model in (base if isinstance(base,list) else [base]):
        for k in (range(4) if tta else [0]):
            with torch.autocast('cuda',dtype=torch.bfloat16):p,_=model(torch.rot90(x,k,(-2,-1)))
            predictions.append(torch.rot90(p.float().sigmoid(),-k,(-2,-1)))
    return torch.stack(predictions).mean(0)

@torch.inference_mode()
def validate(base,model,loader,tta=False):
    model.eval();ious=[];before=[]
    for x,native,grid,y in loader:
        x,native,grid,y=[z.cuda(non_blocking=True) for z in (x,native,grid,y)]
        p=F.grid_sample(teacher_probability(base,x,tta),grid,align_corners=False)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(native,p)
        g=y>.5
        for pred,collection in [(z>0,ious),(p>.55,before)]:
            collection.extend(((pred&g).sum((1,2,3))/(pred|g).sum((1,2,3)).clamp(min=1)).cpu().tolist())
    model.train();return {'iou':float(np.mean(ious)),'base_iou':float(np.mean(before))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='pixel_split');p.add_argument('--split',default='train');p.add_argument('--base',default='weights/refiner_native_split/best.pth')
    p.add_argument('--init',default='');p.add_argument('--iters',type=int,default=12000);p.add_argument('--batch',type=int,default=96);p.add_argument('--lr',type=float,default=.0004)
    p.add_argument('--raw-input',action='store_true');p.add_argument('--base-encoder',default='resnet34');p.add_argument('--base-detail',action='store_true');p.add_argument('--base-size',type=int,default=192);p.add_argument('--base-min-side',type=float,default=24.);p.add_argument('--teacher-tta',action='store_true')
    p.add_argument('--second-base',default='');p.add_argument('--second-dino-kind',default='dinov2');args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(0);torch.manual_seed(1731);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    options=dict(raw_input=args.raw_input,size=args.base_size,min_side=args.base_min_side)
    data=PixelDataset('splits/'+args.split+'.json',**options);val=PixelDataset('splits/val.json',train=False,**options)
    loader=DataLoader(data,batch_size=args.batch,sampler=RandomSampler(data,replacement=True,num_samples=args.iters*args.batch),num_workers=10,pin_memory=True,persistent_workers=True)
    vloader=DataLoader(val,batch_size=args.batch,num_workers=4,pin_memory=True)
    base=build_refiner(encoder=args.base_encoder,detail=args.base_detail).cuda().eval();base.load_state_dict(torch.load(args.base,map_location='cpu',weights_only=False)['model']);base.requires_grad_(False)
    if args.second_base:
        second=build_refiner(dino=True,dino_kind=args.second_dino_kind).cuda().eval()
        second.load_state_dict(torch.load(args.second_base,map_location='cpu',weights_only=False)['model']);second.requires_grad_(False)
        base=[base,second]
    model=PixelRefiner().cuda()
    if args.init:model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=False)['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01);ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    out=Path('weights')/args.name;out.mkdir(parents=True,exist_ok=True);(out/'args.json').write_text(json.dumps(vars(args),indent=2));start=time.time();running={};best=-1
    for step,(x,native,grid,y) in enumerate(loader,1):
        x,native,grid,y=[z.cuda(non_blocking=True) for z in (x,native,grid,y)]
        p=F.grid_sample(teacher_probability(base,x,args.teacher_tta),grid,align_corners=False)
        opt.param_groups[0]['lr']=args.lr*min(1,step/200)*(.03+.97*.5*(1+math.cos(math.pi*step/args.iters)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(native,p)
        z=z.float();prob=z.sigmoid();bce=F.binary_cross_entropy_with_logits(z,y);dice=(1-(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
        loss=2*bce+dice;loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.999,(step+1)/(step+10))
            for k,v in model.state_dict().items():ema[k].lerp_(v,1-decay)
        for k,v in [('bce',bce),('dice',dice)]:running[k]=running.get(k,0.)+float(v)
        if step%100==0:
            print(json.dumps(dict(step=step,elapsed=round(time.time()-start,1),**{k:v/100 for k,v in running.items()})),flush=True);running={}
        if step%1000==0 or step==args.iters:
            state={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema);score=validate(base,model,vloader,args.teacher_tta)
            print(json.dumps(dict(step=step,validation=score)),flush=True)
            with open(out/'validation.jsonl','a') as f:f.write(json.dumps(dict(step=step,**score))+'\n')
            torch.save({'model':ema,'iteration':step},out/'ema.tmp');os.replace(out/'ema.tmp',out/'ema.pth')
            if score['iou']>best:best=score['iou'];torch.save({'model':ema,'iteration':step},out/'best.pth')
            model.load_state_dict(state)
if __name__=='__main__':main()
