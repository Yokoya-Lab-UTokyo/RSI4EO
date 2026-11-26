import argparse,json,random,math,time,os,copy
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from torch.nn import functional as F
from pycocotools import mask as mu
from boundary_model import build_boundary
cv2.setNumThreads(0)
class BoundaryData(Dataset):
    def __init__(self,length,size=128,pseudo=None):
        self.length=length;self.size=size;self.items=[];self.pseudo_items=[]
        coco=json.load(open('/app/data/train/annotations.json'))
        for im in coco['images']:
            image=cv2.imread('/app/data/train/images/'+im['file_name'],0)
            anns=[a for a in coco['annotations'] if a['image_id']==im['id']];gtr=[mu.merge(mu.frPyObjects(a['segmentation'],800,800)) for a in anns];pred_by_gt=[[] for _ in anns]
            for folder in ['experiments/train_hybrid_ref2000','experiments/train_hybrid_ref4000_cfar','experiments/train_center3000','experiments/local_boundary_base','experiments/local_dino_refiner']:
                path=Path(folder)/(Path(im['file_name']).stem+'.json')
                if not path.exists():continue
                pred=json.load(open(path))['instances']
                if not pred:continue
                iou=mu.iou([p['rle'] for p in pred],gtr,[0]*len(gtr))
                for j in range(len(gtr)):
                    k=int(iou[:,j].argmax())
                    if iou[k,j]>.35:pred_by_gt[j].append(mu.decode(pred[k]['rle']))
            for j,ann in enumerate(anns):
                gt=mu.decode(gtr[j]);ys,xs=np.where(gt)
                if len(xs)<8:continue
                self.items.append((image,gt,pred_by_gt[j],(xs.min(),ys.min(),xs.max()+1,ys.max()+1)))
        if pseudo:
            for path in sorted(Path(pseudo).glob('*.npz')):
                image=cv2.imread('/app/data/unlabeled/images/'+path.stem+'.jpg',0);label=np.load(path)['label']
                for k in np.unique(label):
                    if k==0 or k==65535:continue
                    gt=(label==k).astype(np.uint8);ys,xs=np.where(gt)
                    if len(xs)<8:continue
                    self.pseudo_items.append((image,gt,[],(xs.min(),ys.min(),xs.max()+1,ys.max()+1)))
            print('boundary pseudo instances',len(self.pseudo_items),flush=True)
    def __len__(self):return self.length
    def __getitem__(self,idx):
        image,gt,preds,box=random.choice(self.pseudo_items if self.pseudo_items and random.random()<.5 else self.items);s=self.size;x0,y0,x1,y1=box
        if max(x1-x0,y1-y0)>s*.8:
            ys,xs=np.where(gt);k=random.randrange(len(xs));cx=float(xs[k]);cy=float(ys[k])
        else:cx=(x0+x1)/2;cy=(y0+y1)/2
        scale=1. if random.random()<.7 else random.uniform(.65,1.6);angle=random.randrange(4)*90;mat=cv2.getRotationMatrix2D((cx,cy),angle,scale);mat[0,2]+=s/2-cx+random.randint(-s//4,s//4);mat[1,2]+=s/2-cy+random.randint(-s//4,s//4)
        if scale==1:mat[:,2]=np.round(mat[:,2])
        im=cv2.warpAffine(image,mat,(s,s),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)/255
        target=cv2.warpAffine(gt,mat,(s,s),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        if preds and random.random()<.55:
            prior=cv2.warpAffine(random.choice(preds),mat,(s,s),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        else:prior=target.copy()
        if random.random()<.65:
            radius=random.choice([0,1,1,2]);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
            prior=cv2.dilate(prior,kernel) if random.random()<.5 else cv2.erode(prior,kernel)
        if random.random()<.5:
            shift=np.array([[1,0,random.uniform(-1.2,1.2)],[0,1,random.uniform(-1.2,1.2)]],np.float32);prior=cv2.warpAffine(prior,shift,(s,s),flags=cv2.INTER_LINEAR)
        sigma=random.uniform(.35,1.2);prior=cv2.GaussianBlur(prior,(7,7),sigma)
        prior=np.clip(prior+np.random.normal(0,.01,prior.shape).astype(np.float32),0,1)
        if random.random()<.1:prior=target*.98+.01
        im=np.clip(np.power(im,random.uniform(.75,1.3))*random.uniform(.8,1.25)+random.uniform(-.02,.02),0,1)
        if random.random()<.15:im=np.clip(im+np.random.normal(0,.012,im.shape).astype(np.float32),0,1)
        x=np.stack([im,prior]);y=target[None]
        if random.random()<.5:x=x[:,:,::-1].copy();y=y[:,:,::-1].copy()
        return torch.from_numpy(x),torch.from_numpy(y)
def main():
    p=argparse.ArgumentParser();p.add_argument('--iters',type=int,default=8000);p.add_argument('--batch',type=int,default=48);p.add_argument('--lr',type=float,default=.0005);p.add_argument('--out',default='weights/boundary.pt');p.add_argument('--arch',default='small');p.add_argument('--pseudo');a=p.parse_args();torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.manual_seed(103);random.seed(103);np.random.seed(103)
    model=build_boundary(a.arch).cuda()
    if a.arch in ('r18','r34'):
        source='weights/refine_r18_iou_s4000.pt' if a.arch=='r18' else 'weights/refine_r34_soft3_s6000.pt'
        model.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['model'],strict=False);torch.nn.init.zeros_(model.head.weight);torch.nn.init.zeros_(model.head.bias)
    elif a.arch in ('dino_ft','dino2_ft'):
        source='weights/refine_dino2natural_s8000.pt' if a.arch=='dino2_ft' else 'weights/refine_dino2_s8000.pt'
        model.refiner.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['model'],strict=False)
        torch.nn.init.zeros_(model.refiner.head.weight);torch.nn.init.zeros_(model.refiner.head.bias)
    ema=copy.deepcopy(model).eval()
    if a.arch in ('dino_ft','dino2_ft'):
        groups=[{'params':[v for n,v in model.named_parameters() if v.requires_grad and not n.startswith('refiner.dino.')],'multiplier':1.}, {'params':[v for n,v in model.named_parameters() if v.requires_grad and n.startswith('refiner.dino.')],'multiplier':.03}]
    else:groups=[{'params':model.parameters(),'multiplier':1.}]
    opt=torch.optim.AdamW(groups,lr=a.lr,weight_decay=.0001);ds=BoundaryData(a.iters*a.batch,pseudo=a.pseudo);loader=DataLoader(ds,batch_size=a.batch,num_workers=6,pin_memory=True,persistent_workers=True);start=time.time();avg=0;out=Path(a.out);model.train()
    for step,(x,y) in enumerate(loader,1):
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
        for group in opt.param_groups:group['lr']=a.lr*group['multiplier']*min(1,step/100)*(.05+.95*(1+math.cos(math.pi*step/a.iters))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x).float();prob=logits.sigmoid();bce=F.binary_cross_entropy_with_logits(logits,y);dice=(1-(2*(prob*y).sum((1,2,3))+1)/((prob+y).sum((1,2,3))+1)).mean();loss=bce+.5*dice
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        with torch.no_grad():
            decay=min(.995,(step+1)/(step+10))
            for ep,mp in zip(ema.parameters(),model.parameters()):
                if mp.requires_grad:ep.lerp_(mp,1-decay)
            for eb,mb in zip(ema.buffers(),model.buffers()):eb.copy_(mb)
        avg+=loss.item()/100
        if step%100==0:print(json.dumps({'step':step,'seconds':round(time.time()-start,1),'loss':round(avg,4)}),flush=True);avg=0
        if step%2000==0 or step==a.iters:
            state=ema.state_dict()
            if a.arch in ('dino_ft','dino2_ft'):
                from dino_model import compact_state
                state={'refiner.'+k:v for k,v in compact_state(ema.refiner).items()}
            ck={'model':state,'args':vars(a),'step':step};torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out);torch.save(ck,out.with_name(out.stem+f'_s{step}.pt'))
if __name__=='__main__':main()
