"""Learn SAR features from the paired unlabelled optical foundation features."""
import argparse,json,os,time,random
from pathlib import Path
import cv2,numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from transformers import AutoModel
from advanced_model import ResEncoder,Conv

class Pairs(Dataset):
 def __init__(self,length,crop):
  self.x=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
  self.length,self.crop=length,crop
 def __len__(self):return self.length
 def __getitem__(self,i):
  rng=np.random.default_rng(1200000+i)
  idx=rng.integers(len(self.x));size=int(rng.integers(self.crop,2*self.crop+1))
  top,left=rng.integers(1024-size+1,size=2)
  x=cv2.resize(self.x[idx,top:top+size,left:left+size],(self.crop,self.crop)).astype('float32')/255
  x=np.rot90(x,int(rng.integers(4)))
  if rng.random()<.5:x=x[:,::-1]
  x=x.copy()
  x[:,:,3]=np.clip(x[:,:,3]**rng.uniform(.8,1.2)*rng.uniform(.85,1.15),0,1)
  return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--iters',type=int,default=15000)
 p.add_argument('--batch',type=int,default=32);p.add_argument('--crop',type=int,default=256)
 p.add_argument('--out',default='weights/sar_pretrained.pt');a=p.parse_args()
 torch.set_num_threads(6);cv2.setNumThreads(0);torch.manual_seed(112)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 teacher=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
 sar=ResEncoder(34,True).cuda()
 head=nn.Sequential(Conv(768,384),nn.Conv2d(384,1024,1)).cuda()
 params=list(sar.parameters())+list(head.parameters())
 opt=torch.optim.AdamW([{'params':sar.parameters(),'lr':.00015},{'params':head.parameters(),'lr':.0006}],weight_decay=.01)
 ds=Pairs(a.iters*a.batch,a.crop);dl=DataLoader(ds,batch_size=a.batch,num_workers=10,pin_memory=True,persistent_workers=True)
 mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
 std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 dm=torch.tensor([.430,.411,.296],device='cuda')[None,:,None,None]
 dst=torch.tensor([.213,.156,.143],device='cuda')[None,:,None,None]
 t=time.time()
 for step,x in enumerate(dl,1):
  x=x.cuda(non_blocking=True)
  for g,lr in zip(opt.param_groups,[.00015,.0006]):g['lr']=lr*min(step/200,1)*(.1+.9*(1-step/a.iters)**.9)
  raw=x[:,3:4];mu=raw.mean((-1,-2),keepdim=True);sd=raw.std((-1,-2),keepdim=True).clamp_min(.06)
  inp=torch.cat([raw,((raw-mu)/sd*.2+.45).clamp(0,1),F.avg_pool2d(raw,5,1,2)],1)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   with torch.no_grad():
    z=teacher(pixel_values=(x[:,:3]-dm)/dst).last_hidden_state[:,5:]
    z=z.transpose(1,2).reshape(-1,1024,a.crop//16,a.crop//16)
    z=F.avg_pool2d(z,2)
   fs=sar((inp-mean)/std)
   pred=head(torch.cat([F.avg_pool2d(fs[3],2),fs[4]],1))
   loss=(1-F.cosine_similarity(pred.float(),z.float(),dim=1)).mean()
   loss+=.05*F.mse_loss(pred.float(),z.float())
  loss.backward();torch.nn.utils.clip_grad_norm_(params,5);opt.step()
  if step%100==0:print(json.dumps({'step':step,'loss':loss.item(),'seconds':time.time()-t}),flush=True)
  if step%2500==0 or step==a.iters:
   path=Path(a.out);path.parent.mkdir(exist_ok=True,parents=True)
   torch.save({'sar':sar.state_dict(),'head':head.state_dict(),'step':step},str(path)+'.tmp');os.replace(str(path)+'.tmp',path)
 print('complete',time.time()-t,flush=True)
if __name__=='__main__':main()
