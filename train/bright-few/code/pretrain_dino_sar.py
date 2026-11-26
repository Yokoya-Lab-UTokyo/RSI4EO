"""Paired, confidence-weighted adaptation of DINOv3 from optical to SAR."""
import argparse,os,time,json
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from transformers import AutoModel
from transformers.utils import logging

class Pairs(Dataset):
 def __init__(self,length,crop,pseudo='/app/cache/pseudo_v1.npy',building_focus=False):
  self.x=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
  self.q=np.load(pseudo,mmap_mode='r')
  self.length,self.crop=length,crop
  self.building_focus=building_focus
 def __len__(self):return self.length
 def __getitem__(self,i):
  rng=np.random.default_rng(i+71200000)
  for retry in range(4):
   idx=int(rng.integers(len(self.x)));size=int(rng.integers(self.crop,2*self.crop+1))
   if self.building_focus and rng.random()<.75:
    coarse=self.q[idx,::16,::16,1].astype('float32')
    points=np.argwhere(coarse>180)
    if len(points):
     cy,cx=points[int(rng.integers(len(points)))];cy,cx=int(cy*16),int(cx*16)
     top,left=int(np.clip(cy-rng.integers(size),0,1024-size)),int(np.clip(cx-rng.integers(size),0,1024-size))
    else:top,left=rng.integers(1024-size+1,size=2)
   else:top,left=rng.integers(1024-size+1,size=2)
   x=cv2.resize(self.x[idx,top:top+size,left:left+size],(self.crop,self.crop))
   if (x[:,:,:3].sum(-1)>0).mean()>.6:break
  q=cv2.resize(self.q[idx,top:top+size,left:left+size],(self.crop,self.crop))
  x=x.astype('float32')/255;q=q.astype('float32')/255
  k=int(rng.integers(4));x,q=np.rot90(x,k),np.rot90(q,k)
  if rng.random()<.5:x,q=x[:,::-1],q[:,::-1]
  x=x.copy()
  valid=(x[:,:,:3].sum(-1)>0)&(x[:,:,3]>0)
  if self.building_focus:
   stable=(.2*q[:,:,0]+4*q[:,:,1]*(q[:,:,1]>.75)+.02*(q[:,:,2]+q[:,:,3]))*valid
  else:stable=(q[:,:,0]+q[:,:,1]+.15*(q[:,:,2]+q[:,:,3]))*valid
  x[:,:,3]=(x[:,:,3]**rng.uniform(.8,1.2)*rng.uniform(.85,1.15)).clip(0,1)
  return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(stable))

def main():
 p=argparse.ArgumentParser();p.add_argument('--iters',type=int,default=18000)
 p.add_argument('--batch',type=int,default=24);p.add_argument('--crop',type=int,default=256)
 p.add_argument('--out',default='weights/sar_dino_pretrained.pt');p.add_argument('--lr',type=float,default=.00002)
 p.add_argument('--resume',default='');p.add_argument('--pseudo',default='/app/cache/pseudo_v1.npy')
 p.add_argument('--building-focus',action='store_true');p.add_argument('--multilayer',action='store_true')
 p.add_argument('--foundation',choices=['v2','v3'],default='v3');p.add_argument('--save-every',type=int,default=3000)
 p.add_argument('--reconstruct',type=float,default=0.)
 a=p.parse_args();torch.set_num_threads(6);cv2.setNumThreads(0);torch.manual_seed(239)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 logging.disable_progress_bar()
 v2=a.foundation=='v2';patch=14 if v2 else 16;skip=1 if v2 else 5
 if a.crop%patch:raise ValueError('Crop must be divisible by the encoder patch size')
 path='/opt/checkpoints/hf/dinov2-large' if v2 else '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'
 teacher=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
 student=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').cuda().train()
 if a.resume:student.load_state_dict(torch.load(a.resume,map_location='cpu',weights_only=False)['model'])
 dm=torch.tensor([.485,.456,.406] if v2 else [.430,.411,.296],device='cuda')[None,:,None,None]
 std=torch.tensor([.229,.224,.225] if v2 else [.213,.156,.143],device='cuda')[None,:,None,None]
 stats_path=Path('weights/feature_stats_v2.pt' if v2 else 'weights/feature_stats.pt')
 if not stats_path.exists():
  total=torch.zeros(1024,device='cuda');count=0
  samples=Pairs(512,a.crop,a.pseudo,a.building_focus)
  for images,_ in DataLoader(samples,batch_size=16,num_workers=4):
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    features=teacher(pixel_values=(images.cuda()[:,:3]-dm)/std).last_hidden_state[:,skip:].float()
   total+=features.sum((0,1));count+=features.shape[0]*features.shape[1]
  torch.save({'mean':(total/count).cpu(),'foundation':a.foundation},str(stats_path)+'.tmp')
  os.replace(str(stats_path)+'.tmp',stats_path)
 stats=torch.load(stats_path,map_location='cpu',weights_only=True)
 center=stats['mean'].cuda()[None,:,None,None]
 groups=[{'params':[v for k,v in student.named_parameters() if not k.startswith('embeddings.')],'lr':a.lr},
         {'params':[v for k,v in student.named_parameters() if k.startswith('embeddings.')],'lr':a.lr*3}]
 reconstruction=None;learning_rates=[a.lr,a.lr*3]
 if a.reconstruct:
  reconstruction=torch.nn.Sequential(torch.nn.Conv2d(1024,512,1),torch.nn.GELU(),torch.nn.Conv2d(512,patch*patch,1),torch.nn.PixelShuffle(patch)).cuda()
  groups.append({'params':reconstruction.parameters(),'lr':a.lr*10});learning_rates.append(a.lr*10)
 opt=torch.optim.AdamW(groups,weight_decay=.04)
 ds=Pairs(a.iters*a.batch,a.crop,a.pseudo,a.building_focus);dl=DataLoader(ds,batch_size=a.batch,num_workers=10,pin_memory=True,persistent_workers=True)
 t=time.time();side=a.crop//patch
 for step,(x,stable) in enumerate(dl,1):
  x,stable=x.cuda(non_blocking=True),stable.cuda(non_blocking=True)[:,None]
  for g,lr in zip(opt.param_groups,learning_rates):g['lr']=lr*min(step/200,1)*(.1+.9*(1-step/a.iters)**.9)
  raw=x[:,3:4];mu=raw.mean((-2,-1),keepdim=True);sd=raw.std((-2,-1),keepdim=True).clamp_min(.06)
  so=torch.cat([raw,((raw-mu)/sd*.2+.45).clamp(0,1),F.avg_pool2d(raw,5,1,2)],1)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   with torch.no_grad():
    ot=teacher(pixel_values=(x[:,:3]-dm)/std,output_hidden_states=a.multilayer)
    target=ot.last_hidden_state[:,skip:].transpose(1,2).reshape(-1,1024,side,side).float()
   osar=student(pixel_values=(so-dm)/std,output_hidden_states=a.multilayer)
   pred=osar.last_hidden_state[:,skip:].transpose(1,2).reshape(-1,1024,side,side).float()
   w=F.adaptive_avg_pool2d(stable,(side,side))[:,0]
   loss_map=1-F.cosine_similarity(pred-center,target-center,dim=1)
   loss=(loss_map*w).sum()/w.sum().clamp_min(1)
   pp=F.avg_pool2d(pred-center,2);tp=F.avg_pool2d(target-center,2);wp=F.avg_pool2d(w[:,None],2)[:,0]
   lp=((1-F.cosine_similarity(pp,tp,dim=1))*wp).sum()/wp.sum().clamp_min(1)
   loss=.6*loss+.4*lp+.1*((pred-target).square().mean(1)*w).sum()/w.sum().clamp_min(1)
   if a.multilayer:
    for layer in (6,12,18):
     with torch.no_grad():
      tt=(teacher.layernorm if v2 else teacher.norm)(ot.hidden_states[layer])[:,skip:].transpose(1,2).reshape(-1,1024,side,side).float()
      ct=tt.mean((0,2,3),keepdim=True)
     pp=(student.layernorm if v2 else student.norm)(osar.hidden_states[layer])[:,skip:].transpose(1,2).reshape(-1,1024,side,side).float()
     ll=(1-F.cosine_similarity(pp-ct,tt-ct,dim=1))*w
     loss+=.15*ll.sum()/w.sum().clamp_min(1)
   if reconstruction is not None:
    rebuilt=reconstruction(pred)
    texture=F.avg_pool2d(so[:,1:2],3,1,1)
    valid=(x[:,:3].sum(1,keepdim=True)>0).float()*F.max_pool2d((raw>0).float(),15,1,7)
    reconstruction_loss=((rebuilt.float()-texture).square()*valid).sum()/valid.sum().clamp_min(1)
    loss+=a.reconstruct*reconstruction_loss
  loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),2);opt.step()
  if step%100==0:print(json.dumps({'step':step,'loss':loss.item(),'seconds':time.time()-t}),flush=True)
  if step%a.save_every==0 or step==a.iters:
   out=Path(a.out);out.parent.mkdir(exist_ok=True,parents=True)
   ck={'model':{k:v.detach().cpu() for k,v in student.state_dict().items()},'step':step,'center':stats['mean'],'args':vars(a)}
   if reconstruction is not None:ck['reconstruction']={k:v.detach().cpu() for k,v in reconstruction.state_dict().items()}
   torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
   numbered=out.with_name(out.stem+f'_{step}.pt');torch.save(ck,str(numbered)+'.tmp');os.replace(str(numbered)+'.tmp',numbered)
 print('complete',time.time()-t,flush=True)
if __name__=='__main__':main()
