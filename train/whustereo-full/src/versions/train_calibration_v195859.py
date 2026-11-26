import argparse,json,random,math,time,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from calibration import Calibration

def metric(pred,indices,data):
    hist=data['hist'][indices];n=data['n'][indices];mids=np.arange(-63.975,64,.05)
    good=(hist*(np.abs(mids[None]-pred[:,None])<=3)).sum()
    return float(good/n.sum())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',default='/app/calibration_data.npz');ap.add_argument('--out',default='weights/calibration.pt');ap.add_argument('--steps',type=int,default=5000);ap.add_argument('--seed',type=int,default=77);ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--hidden',type=int,default=128);ap.add_argument('--all-data',action='store_true');ap.add_argument('--mixup',type=float,default=0.);ap.add_argument('--holdout-city',type=int,default=-1);ap.add_argument('--equivariant',action='store_true');ap.add_argument('--shift-aug',type=float,default=0.);args=ap.parse_args()
 torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
 data=np.load(args.data);hold=set(json.load(open('local_val.json')))
 train=np.array([i for i,id in enumerate(data['ids']) if args.all_data or id not in hold]);val=np.array([i for i,id in enumerate(data['ids']) if id in hold])
 if args.holdout_city>=0:
  train=np.array([i for i,id in enumerate(data['ids']) if data['city'][i]!=args.holdout_city and id not in hold]);val=np.where(data['city']==args.holdout_city)[0]
 x=torch.tensor(data['x'],device='cuda');y=torch.tensor(data['y'],device='cuda');cities=torch.tensor(data['city'],device='cuda')
 net=Calibration(x.shape[1],args.hidden,args.equivariant).cuda();xt,_=net.transform(x[train]);net.center.copy_(xt.mean(0));net.spread.copy_(xt.std(0).clamp_min(.05));opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.03)
 best=0.;start=time.time()
 for step in range(args.steps):
  net.train();ix=np.random.choice(train,64,replace=True);xx=x[ix].clone();yy=y[ix].clone()
  if args.shift_aug:
   offset=torch.randn(64,device='cuda')*args.shift_aug;xx[:,net.semantic_dim:net.semantic_dim+16]+=offset[:,None]/16;yy-=offset
  city_target=cities[ix]
  if args.mixup:
   ix2=np.random.choice(train,64,replace=True);lam=float(np.random.beta(args.mixup,args.mixup));xx=lam*xx+(1-lam)*x[ix2];yy=lam*yy+(1-lam)*y[ix2]
   city_target=lam*F.one_hot(cities[ix],4).float()+(1-lam)*F.one_hot(cities[ix2],4).float()
  pred,cls=net(xx,return_city=True)
  loss=F.smooth_l1_loss(pred,yy,beta=1.)+.1*F.cross_entropy(cls,city_target)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
  for g in opt.param_groups:g['lr']=args.lr*(.1+.9*.5*(1+math.cos(math.pi*(step+1)/args.steps)))
  if (step+1)%100==0:
   net.eval()
   with torch.no_grad():pv=net(x[val]).cpu().numpy();pt=net(x[train]).cpu().numpy()
   score=metric(pv,val,data);trscore=metric(pt,train,data)
   item=dict(step=step+1,val_score=score,train_score=trscore,bias_mae=float(np.mean(abs(pv-data['y'][val]))),seconds=round(time.time()-start,1))
   print(json.dumps(item),flush=True)
   if score>best:
    best=score;tmp=args.out+'.tmp';torch.save({'model':net.state_dict(),'config':net.config,'args':vars(args),'step':step+1,'score':score},tmp);os.replace(tmp,args.out)
   if (step+1)%500==0:torch.save({'model':net.state_dict(),'config':net.config,'args':vars(args),'step':step+1,'score':score},args.out.replace('.pt','_last.pt'))
 print('BEST',best,flush=True)
if __name__=='__main__':main()
