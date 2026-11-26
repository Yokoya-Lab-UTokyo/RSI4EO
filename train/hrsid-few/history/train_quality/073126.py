"""Calibrate native-pixel mask quality using supplied labels and neural pseudo-labels."""
import os,time,random,math,json,argparse,copy
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from pycocotools import mask as mu
from train_refine import RefineData
from quality_model import MaskQuality

class QualityData(Dataset):
    def __init__(self,length,pseudo=None):
        self.data=RefineData(length,pseudo=pseudo);self.length=length;self.predicted=[]
        source=Path('experiments/local_boundary_base')
        p=json.load(open('/app/data/train/annotations.json'))
        for i,im in enumerate(p['images']):
            path=source/(Path(im['file_name']).stem+'.json')
            if not path.exists():continue
            label=self.data.labels[i];gts=[(label==k).astype(np.uint8) for k in np.unique(label)[1:]]
            for inst in json.load(open(path))['instances']:
                mask=mu.decode(inst['rle']);best=max([((mask*gt).sum()/max(1,np.logical_or(mask,gt).sum()),gt) for gt in gts],key=lambda q:q[0]) if gts else (0,np.zeros_like(mask))
                x,y,w,h=mu.toBbox(inst['rle']);self.predicted.append((i,mask,best[1],(x,y,x+w,y+h)))
    def __len__(self):return self.length
    def __getitem__(self,index):
        d=self.data
        if self.predicted and random.random()<.35:
            i,mask,gt,bb=random.choice(self.predicted);mask=mask.copy();gt=gt.copy()
        else:
            negative=random.random()<.2
            pool=d.negs if negative else (d.pseudo_items if d.pseudo_items and random.random()<.5 else d.items)
            i,k,bb=random.choice(pool);gt=(d.labels[i]==k).astype(np.uint8) if k else np.zeros_like(d.labels[i],np.uint8)
            if k:mask=gt.copy()
            else:
                x0,y0,x1,y1=map(int,bb);mask=np.zeros_like(gt);mask[y0:y1,x0:x1]=(d.images[i][y0:y1,x0:x1]>random.uniform(70,160)).astype(np.uint8)
        image=d.images[i];x0,y0,x1,y1=bb;cx=(x0+x1)/2;cy=(y0+y1)/2;bw=x1-x0;bh=y1-y0
        if random.random()<.8:
            amount=random.uniform(0,.4);mat=cv2.getRotationMatrix2D((cx,cy),random.uniform(-20,20)*amount/.4,random.uniform(1-amount,1+amount));mat[:,2]+=np.array([random.uniform(-amount,amount)*bw,random.uniform(-amount,amount)*bh])
            mask=cv2.warpAffine(mask,mat,(800,800),flags=cv2.INTER_NEAREST)
        if random.random()<.5:
            radius=random.choice([1,1,2]);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1));mask=(cv2.dilate if random.random()<.5 else cv2.erode)(mask,kernel)
        iou=float((mask*gt).sum()/max(1,np.logical_or(mask,gt).sum()));target=(iou>=np.linspace(.5,.95,10)).astype(np.float32)
        yy,xx=np.where(mask)
        if len(xx):cx=(xx.min()+xx.max()+1)/2;cy=(yy.min()+yy.max()+1)/2;bw=xx.max()+1-xx.min();bh=yy.max()+1-yy.min()
        side=max(16,max(bw,bh)*random.uniform(1.8,2.5));scale=192/side;angle=random.randrange(4)*90 if random.random()<.7 else random.uniform(-180,180)
        mat=cv2.getRotationMatrix2D((cx,cy),angle,scale);mat[:,2]+=np.array([96-cx,96-cy]);crop=cv2.warpAffine(image,mat,(192,192),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)/255;prompt=cv2.warpAffine(mask.astype(np.float32),mat,(192,192),flags=cv2.INTER_LINEAR)
        crop=np.clip(crop**random.uniform(.8,1.25)*random.uniform(.8,1.2),0,1);inp=np.stack([crop,crop,prompt])
        if random.random()<.5:inp=inp[:,:,::-1].copy()
        return torch.from_numpy(inp),torch.from_numpy(target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/quality.pt');p.add_argument('--iters',type=int,default=8000);p.add_argument('--batch',type=int,default=64);p.add_argument('--pseudo');p.add_argument('--arch',default='r34');a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(0);torch.manual_seed(139);random.seed(139);np.random.seed(139);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    model=MaskQuality(a.arch).cuda();state=torch.load('weights/refine_dino2natural_s8000.pt' if a.arch=='dino2_ft' else 'weights/refine_r34_iou_s8000.pt',map_location='cpu',weights_only=False)['model'];model.load_state_dict({k:v for k,v in state.items() if k.startswith(('enc.','dino.'))},strict=False);ema=copy.deepcopy(model).eval();loader=DataLoader(QualityData(a.iters*a.batch,a.pseudo),batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True);opt=torch.optim.AdamW([{'params':[v for n,v in model.named_parameters() if v.requires_grad and not n.startswith('dino.')],'lr':.0001},{'params':[v for n,v in model.named_parameters() if v.requires_grad and n.startswith('dino.')],'lr':.000002}],weight_decay=.0005);start=time.time();avg=0.;model.train()
    for step,(im,target) in enumerate(loader,1):
        factor=min(1,step/100)*(.05+.95*(1+math.cos(math.pi*step/a.iters))/2)
        for group,lr in zip(opt.param_groups,[.0001,.000002]):group['lr']=lr*factor
        im=im.cuda();target=target.cuda();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=F.binary_cross_entropy_with_logits(model(im).float(),target)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();avg+=loss.item()/100
        with torch.no_grad():
            for ep,mp in zip(ema.parameters(),model.parameters()):
                if mp.requires_grad:ep.lerp_(mp,.005)
            for eb,mb in zip(ema.buffers(),model.buffers()):eb.copy_(mb)
        if step%100==0:print(json.dumps({'step':step,'seconds':round(time.time()-start,1),'loss':round(avg,4)}),flush=True);avg=0
        if step%2000==0 or step==a.iters:
            from dino_model import compact_state
            ck={'model':compact_state(ema),'args':vars(a),'step':step};torch.save(ck,a.out+'.tmp');os.replace(a.out+'.tmp',a.out);torch.save(ck,str(Path(a.out).with_name(Path(a.out).stem+f'_s{step}.pt')))
if __name__=='__main__':main()
