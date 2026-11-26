import os,json,random,argparse,time,math,copy
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from torch.nn import functional as F
from pycocotools import mask as mu
from refine_model import Refiner
cv2.setNumThreads(0)
class RefineData(Dataset):
    def __init__(self,length,size=192,pseudo=None,soft_labels=False,contrast=False,strong_photo=False):
        self.length=length;self.size=size;self.soft_labels=soft_labels;self.contrast=contrast;self.strong_photo=strong_photo;self.images=[];self.labels=[];self.softs=[];self.items=[];self.negs=[]
        p=json.load(open('/app/data/train/annotations.json'))
        for i,im in enumerate(p['images']):
            image=cv2.imread('/app/data/train/images/'+im['file_name'],0);label=np.zeros(image.shape,np.uint16)
            for k,a in enumerate([a for a in p['annotations'] if a['image_id']==im['id']],1):
                mask=mu.decode(mu.merge(mu.frPyObjects(a['segmentation'],800,800)));label[mask>0]=k
            self.images.append(image);self.labels.append(label);self.softs.append(None)
            for k in np.unique(label)[1:]:
                yy,xx=np.where(label==k)
                if len(xx)<6:continue
                self.items.append((i,k,(xx.min(),yy.min(),xx.max()+1,yy.max()+1)))
            # Mine bright negative components from the supplied annotated images.
            foreground=(cv2.GaussianBlur(image,(3,3),.6)>100).astype(np.uint8)
            n,l,stats,_=cv2.connectedComponentsWithStats(foreground,8)
            for x,y,w,h,area in stats[1:]:
                if area<8 or max(w,h)>250 or label[max(0,y-4):y+h+4,max(0,x-4):x+w+4].any():continue
                self.negs.append((i,0,(x,y,x+w,y+h)))
        self.pseudo_items=[]
        if pseudo:
            for path in sorted(Path(pseudo).glob('*.npz')):
                image=cv2.imread('/app/data/unlabeled/images/'+path.stem+'.jpg',0)
                pseudo_data=np.load(path);label=pseudo_data['label'];i=len(self.images);self.images.append(image);self.labels.append(label);self.softs.append(pseudo_data['soft'] if 'soft' in pseudo_data else None)
                for k in np.unique(label):
                    if k==0 or k==65535:continue
                    yy,xx=np.where(label==k)
                    if len(xx)<8:continue
                    self.pseudo_items.append((i,int(k),(xx.min(),yy.min(),xx.max()+1,yy.max()+1)))
            print('refinement pseudo instances',len(self.pseudo_items),flush=True)
    def __len__(self):return self.length
    def __getitem__(self,index):
        negative=random.random()<.2
        if negative and self.negs:item=random.choice(self.negs)
        elif self.pseudo_items and random.random()<.55:item=random.choice(self.pseudo_items)
        else:item=random.choice(self.items)
        imid,k,bb=item;image=self.images[imid];label=(self.labels[imid]==k).astype(np.uint8) if k else np.zeros(image.shape,np.uint8)
        if k and self.softs[imid] is not None:
            others=((self.labels[imid]>0)&(self.labels[imid]!=k)).astype(np.uint8);halo=cv2.dilate(label,np.ones((11,11),np.uint8));halo=np.maximum(label,halo*(cv2.dilate(others,np.ones((7,7),np.uint8))==0));label=self.softs[imid].astype(np.float32)/255*halo
        x0,y0,x1,y1=map(float,bb);cx=(x0+x1)/2;cy=(y0+y1)/2;bw=x1-x0;bh=y1-y0
        # Rotate the whole scene around the selected instance and jitter the box prompt.
        angle=random.randrange(4)*90 if random.random()<.4 else random.uniform(-180,180)
        rad=angle*math.pi/180;rw=abs(bw*math.cos(rad))+abs(bh*math.sin(rad));rh=abs(bw*math.sin(rad))+abs(bh*math.cos(rad))
        rw*=random.uniform(.8,1.25);rh*=random.uniform(.8,1.25)
        jx=random.uniform(-.13,.13)*rw;jy=random.uniform(-.13,.13)*rh
        factor=random.uniform(1.6,2.7);side=max(16,max(rw,rh)*factor);scale=self.size/side
        mat=cv2.getRotationMatrix2D((cx,cy),angle,scale);mat[0,2]+=self.size/2-cx+jx*scale;mat[1,2]+=self.size/2-cy+jy*scale
        image=cv2.warpAffine(image,mat,(self.size,self.size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        label=cv2.warpAffine(label.astype(np.float32) if self.soft_labels else label,mat,(self.size,self.size),flags=cv2.INTER_LINEAR if self.soft_labels or self.softs[imid] is not None else cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        prompt=np.zeros(image.shape,np.float32);px=int(self.size/2-rw*scale/2);py=int(self.size/2-rh*scale/2);qx=int(self.size/2+rw*scale/2);qy=int(self.size/2+rh*scale/2);prompt[max(0,py):min(self.size,qy),max(0,px):min(self.size,qx)]=1
        image=image.astype(np.float32)/255
        image=np.clip(np.power(image,random.uniform(.8,1.25))*random.uniform(.8,1.2)+random.uniform(-.015,.015),0,1)
        if self.strong_photo and random.random()<.65:
            image=np.clip(np.power(image,random.uniform(.7,1.4))*random.uniform(.7,1.4)+random.uniform(-.025,.025),0,1)
            if random.random()<.3:
                image=np.clip(image+np.random.normal(0,random.uniform(.005,.025),image.shape).astype(np.float32),0,1)
        if random.random()<.15:image=cv2.GaussianBlur(image,(3,3),random.uniform(.3,.7))
        # Channel three carries the box prompt, while two intensity channels retain visual detail.
        from refine_model import contrast_channel
        inp=np.stack([image,contrast_channel(image) if self.contrast else image,prompt]);target=label[None].astype(np.float32)
        if random.random()<.5:inp=inp[:,:,::-1].copy();target=target[:,:,::-1].copy()
        return torch.from_numpy(inp),torch.from_numpy(target),torch.tensor([float(k>0)])
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/refine.pt');p.add_argument('--iters',type=int,default=8000);p.add_argument('--batch',type=int,default=48);p.add_argument('--size',type=int,default=192);p.add_argument('--lr',type=float,default=.0004);p.add_argument('--seed',type=int,default=35);p.add_argument('--resume');p.add_argument('--pseudo');p.add_argument('--arch',default='r18');p.add_argument('--quality-iou',action='store_true');p.add_argument('--quality-weight',type=float,default=.25);p.add_argument('--soft-labels',action='store_true');p.add_argument('--contrast',action='store_true');p.add_argument('--strong-photo',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    model=Refiner(not a.resume,a.arch).cuda()
    if a.resume:model.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'])
    ds=RefineData(a.iters*a.batch,a.size,pseudo=a.pseudo,soft_labels=a.soft_labels,contrast=a.contrast,strong_photo=a.strong_photo);loader=DataLoader(ds,batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True)
    params=[{'params':[v for n,v in model.named_parameters() if n.startswith('enc.') and v.requires_grad],'lr':a.lr*.3},{'params':[v for n,v in model.named_parameters() if not n.startswith(('enc.','dino.')) and v.requires_grad],'lr':a.lr},{'params':[v for n,v in model.named_parameters() if n.startswith('dino.') and v.requires_grad],'lr':a.lr*.03}];opt=torch.optim.AdamW(params,weight_decay=.0001)
    start=time.time();avg={};out=Path(a.out);model.train()
    for step,(im,gt,positive) in enumerate(loader,1):
        factor=min(1,step/100)*(.05+.95*(1+math.cos(math.pi*step/a.iters))/2)
        for group,mult in zip(opt.param_groups,[.3,1.,.03]):group['lr']=a.lr*mult*factor
        im=im.cuda(non_blocking=True);gt=gt.cuda(non_blocking=True);positive=positive.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,quality=model(im)
            pred=pred.float();prob=pred.sigmoid()
            bce=F.binary_cross_entropy_with_logits(pred,gt)
            dice=1-(2*(prob*gt).sum((1,2,3))+1)/((prob+gt).sum((1,2,3))+1)
            dice=(dice*positive[:,0]).sum()/positive.sum().clamp(min=1)
            binary=(prob.detach()>.5).float()
            iou=((binary*gt).sum((1,2,3))/(binary+gt).clamp(max=1).sum((1,2,3)).clamp(min=1)).clamp(0,1)[:,None]
            qtarget=iou*positive if a.quality_iou else positive
            qloss=F.binary_cross_entropy_with_logits(quality.float(),qtarget)
            loss=bce+dice+a.quality_weight*qloss
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        for k,v in [('loss',loss),('bce',bce),('dice',dice),('quality',qloss)]:avg[k]=avg.get(k,0)+v.item()/100
        if step%100==0:print(json.dumps({'step':step,'seconds':round(time.time()-start,1),**{k:round(v,4) for k,v in avg.items()}}),flush=True);avg={}
        if step%2000==0 or step==a.iters:
            from dino_model import compact_state
            ck={'model':compact_state(model),'args':vars(a),'step':step};torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out);torch.save(ck,out.with_name(out.stem+f'_s{step}.pt'))
if __name__=='__main__':main()
