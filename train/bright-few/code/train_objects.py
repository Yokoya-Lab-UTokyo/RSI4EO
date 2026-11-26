import argparse,json,time,os,random
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from advanced_data import read_sample
from advanced_model import EVENTS
from object_model import ObjectNet

class Objects(Dataset):
 def __init__(self,root,length,size=224,seed=191,label_fraction=.5):
  self.root=Path(root);self.records=np.load(self.root/'records.npy');self.length=length;self.size=size;self.seed=seed
  self.images=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
  self.names=json.load(open('/app/cache/names.json'))
  self.events=[EVENTS.index(n.rsplit('_',1)[0]) for n in self.names]
  labels=sorted(Path('/app/data/train/labels').glob('*.tif'))
  self.labelled=[read_sample('/app/data/train',p.stem)[0] for p in labels]
  self.levents=[EVENTS.index(p.stem.rsplit('_',1)[0]) for p in labels]
  self.groups=[]
  for labelled in [True,False]:
   groups=[]
   for e in range(14):
    ids=[]
    for j,r in enumerate(self.records):
     idx=int(r[0]);ev=self.levents[-idx-1] if idx<0 else self.events[idx]
     if (idx<0)==labelled and ev==e:ids.append(j)
    groups.append(np.asarray(ids))
   self.groups.append(groups)
  self.mask_cache={}
  self.label_fraction=label_fraction
 def __len__(self):return self.length
 def __getitem__(self,index):
  rng=np.random.default_rng(self.seed*10000000+index)
  labelled=rng.random()<self.label_fraction;ev=int(rng.integers(14));group=self.groups[0 if labelled else 1][ev]
  if not len(group):group=np.concatenate(self.groups[0 if labelled else 1])
  rec=self.records[int(rng.choice(group))];idx,oid,left,top,w,h,area=map(int,rec[:7]);target=rec[7:10].copy()
  x=self.labelled[-idx-1] if idx<0 else self.images[idx]
  event=self.levents[-idx-1] if idx<0 else self.events[idx]
  if idx not in self.mask_cache:
   if len(self.mask_cache)>64:self.mask_cache.clear()
   self.mask_cache[idx]=cv2.imread(str(self.root/f'{idx}.png'),cv2.IMREAD_UNCHANGED)
  ids=self.mask_cache[idx]
  side=int(np.clip(max(w,h)*rng.uniform(1.5,2.8)+rng.uniform(24,56),96,1024))
  cy=top+h/2+rng.uniform(-.08,.08)*side;cx=left+w/2+rng.uniform(-.08,.08)*side
  yy=int(np.clip(cy-side/2,0,1024-side));xx=int(np.clip(cx-side/2,0,1024-side))
  crop=cv2.resize(x[yy:yy+side,xx:xx+side],(self.size,self.size)).astype('float32')/255
  mask=cv2.resize((ids[yy:yy+side,xx:xx+side]==oid).astype('float32'),(self.size,self.size),interpolation=cv2.INTER_LINEAR)
  k=int(rng.integers(4));crop=np.rot90(crop,k);mask=np.rot90(mask,k)
  if rng.random()<.5:crop=crop[:,::-1];mask=mask[:,::-1]
  crop=crop.copy();mask=mask.copy()
  crop[:,:,:3]=(crop[:,:,:3]*rng.uniform(.7,1.3,(1,1,3))+rng.uniform(-.10,.10)).clip(0,1)
  crop[:,:,3]=(crop[:,:,3]**rng.uniform(.7,1.3)*rng.uniform(.8,1.2)+rng.uniform(-.04,.04)).clip(0,1)
  geom=np.array([np.log(max(area,1))/10,np.log(side)/7],dtype='float32')
  inp=np.concatenate([crop,mask[:,:,None]],-1)
  return torch.from_numpy(np.ascontiguousarray(inp.transpose(2,0,1))),torch.tensor(event),torch.from_numpy(geom),torch.from_numpy(target),torch.tensor(idx<0)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='/app/cache/objects_v2');p.add_argument('--resume',default='weights/semi_v1_8000.pt')
 p.add_argument('--out',default='weights/objects.pt');p.add_argument('--iters',type=int,default=8000);p.add_argument('--batch',type=int,default=64)
 p.add_argument('--seed',type=int,default=191);p.add_argument('--dino',action='store_true')
 p.add_argument('--sar-pretrained',default='weights/sar_dino_pretrained.pt')
 p.add_argument('--foundation',choices=['v2','v3'],default='v3');p.add_argument('--refresh-sar',action='store_true')
 p.add_argument('--optical-drop',type=float,default=0.);p.add_argument('--object-resume',default='')
 p.add_argument('--ordinal',action='store_true')
 p.add_argument('--attentive',action='store_true')
 p.add_argument('--expected-sar-pretrained',default='')
 p.add_argument('--label-fraction',type=float,default=.5);p.add_argument('--pseudo-weight',type=float,default=.65)
 p.add_argument('--area-power',type=float,default=0.);p.add_argument('--save-every',type=int,default=2000)
 p.add_argument('--size',type=int,default=224)
 p.add_argument('--lr',type=float,default=.0003);p.add_argument('--encoder-lr',type=float,default=.000008);p.add_argument('--stop-at',type=int,default=0,help='Stop after this step (0: run all steps).');a=p.parse_args()
 torch.set_num_threads(6);cv2.setNumThreads(0);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 config={'use_dino':a.dino,'optical_drop':a.optical_drop,'ordinal':a.ordinal,'attentive':a.attentive,'expected_sar':bool(a.expected_sar_pretrained),'foundation':a.foundation};model=ObjectNet(pretrained=False,**config).cuda()
 ck=torch.load(a.resume,map_location='cpu',weights_only=False)
 model.load_state_dict({k:v for k,v in ck['model'].items() if k.startswith(('opt.','sar.','event.'))},strict=False)
 if a.dino:
  ck=torch.load(a.sar_pretrained,map_location='cpu',weights_only=False)
  model.sdino.load_state_dict(ck['model']);model.center.copy_(ck['center'][None,:,None,None])
 if a.object_resume:
  ck=torch.load(a.object_resume,map_location='cpu',weights_only=False)
  if a.dino and ck.get('config',{}).get('foundation','v3')!=a.foundation:
   ck['model']={k:v for k,v in ck['model'].items() if not k.startswith('sdino.') and k not in ('dmean','dstd','center')}
   old=ck['model']['head.0.weight'].clone()
   if old.shape[1]>=6162:old[:,1024:-18]=0
   ck['model']['head.0.weight']=old
  if ck['model']['head.0.weight'].shape[1]!=model.head[0].in_features:
   old=ck['model']['head.0.weight'];padded=old.new_zeros(old.shape[0],model.head[0].in_features)
   padded[:,:old.shape[1]-18]=old[:,:-18];padded[:,-18:]=old[:,-18:]
   ck['model']['head.0.weight']=padded
  if a.ordinal and ck['model']['head.7.weight'].shape[0]==3:
   ck['model']['head.7.weight']=.5*(ck['model']['head.7.weight'][2:3]-ck['model']['head.7.weight'][:1])
   ck['model']['head.7.bias']=.5*(ck['model']['head.7.bias'][2:3]-ck['model']['head.7.bias'][:1])
  model.load_state_dict(ck['model'],strict=False)
 if a.refresh_sar and a.dino:
  ck=torch.load(a.sar_pretrained,map_location='cpu',weights_only=False)
  model.sdino.load_state_dict(ck['model']);model.center.copy_(ck['center'][None,:,None,None])
 if a.expected_sar_pretrained:
  pre=torch.load(a.expected_sar_pretrained,map_location='cpu',weights_only=False)
  model.expected_head.load_state_dict(pre['model'])
  source=torch.load(pre['args']['source'],map_location='cpu',weights_only=False)
  model.expected_encoder.load_state_dict({k[4:]:v for k,v in source['model'].items() if k.startswith('sar.')})
  del pre,source
 ds=Objects(a.root,a.iters*a.batch,size=a.size,seed=a.seed,label_fraction=a.label_fraction);dl=DataLoader(ds,batch_size=a.batch,num_workers=12,pin_memory=True,persistent_workers=True)
 opt=torch.optim.AdamW([{'params':[v for k,v in model.named_parameters() if k.startswith(('opt.','sar.'))],'lr':a.encoder_lr},
                       {'params':[v for k,v in model.named_parameters() if not k.startswith(('opt.','sar.'))],'lr':a.lr}],weight_decay=.05)
 model.train();start=time.time()
 for step,(x,e,g,q,lab) in enumerate(dl,1):
  x,e,g,q,lab=[v.cuda(non_blocking=True) for v in (x,e,g,q,lab)]
  for group,lr in zip(opt.param_groups,[a.encoder_lr,a.lr]):group['lr']=lr*min(1,step/100)*(.1+.9*(1-step/a.iters)**.9)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   pred=model(x,e,g).float();target=.95*q+.05/3
   weight=torch.where(lab,torch.ones_like(lab,dtype=torch.float32),torch.full_like(lab,a.pseudo_weight,dtype=torch.float32))
   if a.area_power:weight=weight*((g[:,0]*10).exp()/1024).clamp(.125,16).pow(a.area_power)
   loss=(-(target*pred.log_softmax(1)).sum(1)*weight).sum()/weight.sum()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if step%100==0:
   acc=(pred.argmax(1)==q.argmax(1)).float();print(json.dumps({'step':step,'loss':loss.item(),'label_acc':acc[lab].mean().item(),'pseudo_acc':acc[~lab].mean().item(),'seconds':time.time()-start}),flush=True)
  if step%a.save_every==0 or step==a.iters:
   ck={'model':{k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('dino.')},'config':config,'args':vars(a),'step':step}
   out=Path(a.out);torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
   numbered=out.with_name(out.stem+f'_{step}.pt')
   torch.save(ck,str(numbered)+'.tmp');os.replace(str(numbered)+'.tmp',numbered)
  if a.stop_at and step>=a.stop_at:break
 print('complete',time.time()-start,flush=True)

if __name__=='__main__':main()
