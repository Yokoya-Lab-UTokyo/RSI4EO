import os,argparse,random,json,time,math,copy
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from augdata import AugmentedShips,collate
from center_model import CenterNet

def make_target(target,size):
    sz=size//2;out=np.zeros((7,sz,sz),np.float32);out[6]=1
    if len(target['masks']):out[5]=cv2.resize(target['masks'].numpy().max(0),(sz,sz),interpolation=cv2.INTER_NEAREST)
    for x0,y0,x1,y1 in target.get('ignore_boxes',torch.zeros((0,4))).numpy()/2:
        out[6,max(0,int(y0)):min(sz,int(np.ceil(y1))),max(0,int(x0)):min(sz,int(np.ceil(x1)))]=0
    for x0,y0,x1,y1 in target['boxes'].numpy():
        w=max(2,x1-x0);h=max(2,y1-y0);cx=(x0+x1)/4;cy=(y0+y1)/4;ix=min(sz-1,int(cx));iy=min(sz-1,int(cy));sigma=max(.8,min(12,min(w,h)/12));radius=int(np.ceil(3*sigma));xx0=max(0,ix-radius);yy0=max(0,iy-radius);xx1=min(sz,ix+radius+1);yy1=min(sz,iy+radius+1)
        yy,xx=np.mgrid[yy0:yy1,xx0:xx1];gaussian=np.exp(-((xx-ix)**2+(yy-iy)**2)/(2*sigma**2));out[0,yy0:yy1,xx0:xx1]=np.maximum(out[0,yy0:yy1,xx0:xx1],gaussian)
        out[1:5,iy,ix]=[cx-ix,cy-iy,math.log(w/32),math.log(h/32)];out[6,iy,ix]=1
    return torch.from_numpy(out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/center.pt');p.add_argument('--iters',type=int,default=12000);p.add_argument('--batch',type=int,default=12);p.add_argument('--size',type=int,default=512);p.add_argument('--lr',type=float,default=.0004);p.add_argument('--seed',type=int,default=97);p.add_argument('--resume');p.add_argument('--pseudo');p.add_argument('--save-every',type=int,default=3000);a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    model=CenterNet(not a.resume).cuda()
    if a.resume:model.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'])
    ema=copy.deepcopy(model).eval();ds=AugmentedShips(a.size,a.iters*a.batch,.35,pseudo=a.pseudo,labeled_prob=.45,native_prob=.5,balance=True);loader=DataLoader(ds,batch_size=a.batch,num_workers=8,collate_fn=collate,pin_memory=True,persistent_workers=True)
    params=[{'params':[v for n,v in model.named_parameters() if n.startswith('enc.')],'lr':a.lr*.3},{'params':[v for n,v in model.named_parameters() if not n.startswith('enc.')],'lr':a.lr}];opt=torch.optim.AdamW(params,weight_decay=.0001);start=time.time();avg={};out=Path(a.out);model.train()
    for step,(images,targets) in enumerate(loader,1):
        target=torch.stack([make_target(t,a.size) for t in targets]).cuda();im=torch.stack(images).cuda();factor=min(1,step/200)*(.05+.95*(1+math.cos(math.pi*step/a.iters))/2);opt.param_groups[0]['lr']=a.lr*.3*factor;opt.param_groups[1]['lr']=a.lr*factor;opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(im).float();heat=pred[:,0].sigmoid().clamp(1e-5,1-1e-5);gt=target[:,0];valid=target[:,6];pos=(gt==1).float();npos=pos.sum().clamp(min=1)
            focal=(-(heat.log())*(1-heat)**2*pos-torch.log1p(-heat)*heat**2*(1-gt)**4*(gt<1)*valid).sum()/npos
            offset=(F.smooth_l1_loss(pred[:,1:3].sigmoid(),target[:,1:3],reduction='none')*pos[:,None]).sum()/npos
            size=(F.smooth_l1_loss(pred[:,3:5],target[:,3:5],reduction='none')*pos[:,None]).sum()/npos
            sem=pred[:,5].sigmoid();truth=target[:,5];bce=(F.binary_cross_entropy_with_logits(pred[:,5],truth,reduction='none')*valid).sum()/valid.sum().clamp(min=1);dice=(1-(2*(sem*truth*valid).sum((1,2))+1)/(((sem+truth)*valid).sum((1,2))+1)).mean();loss=focal+offset+size+.5*(bce+dice)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        with torch.no_grad():
            decay=min(.995,(step+1)/(step+10))
            for ep,mp in zip(ema.parameters(),model.parameters()):ep.lerp_(mp,1-decay)
            for eb,mb in zip(ema.buffers(),model.buffers()):eb.copy_(mb)
        for k,v in [('loss',loss),('focal',focal),('offset',offset),('size',size),('seg',dice)]:avg[k]=avg.get(k,0)+v.item()/100
        if step%100==0:print(json.dumps({'step':step,'seconds':round(time.time()-start,1),**{k:round(v,4) for k,v in avg.items()}}),flush=True);avg={}
        if step%a.save_every==0 or step==a.iters:
            ck={'model':ema.state_dict(),'args':vars(a),'step':step};torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out);torch.save(ck,out.with_name(out.stem+f'_s{step}.pt'))
if __name__=='__main__':main()
