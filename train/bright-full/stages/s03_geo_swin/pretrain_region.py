"""Train a neural regional damage prior from training coordinates and building labels."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from net import BrightNet

ap=argparse.ArgumentParser();ap.add_argument('--base',required=True);ap.add_argument('--out',default='weights/region_prior.pt');ap.add_argument('--steps',type=int,default=8000);ap.add_argument('--batch',type=int,default=8192);ap.add_argument('--geo-min',type=float,default=.25);ap.add_argument('--jitter',type=float,default=.025);ap.add_argument('--prior-width',type=int,default=128);ap.add_argument('--all-data',action='store_true');args=ap.parse_args()
torch.set_num_threads(3);torch.manual_seed(811);np.random.seed(811)
meta=json.load(open('train_meta_geo.json'));stats=json.load(open('geo_stats.json'))
points=[];counts=np.ones((15,3))*1000
for r in meta['samples']:
    if r['val'] and not args.all_data:continue
    ev=r['event'];counts[ev]+=np.array(r['counts'][1:])
    g=np.array(r['geo']);mean=np.array(stats[r['name'].rsplit('_',1)[0]]['mean'])
    for cl in range(1,4):
        pix=np.array(r['coords'][str(cl)],dtype=np.float64)
        if len(pix)==0:continue
        xy=(g[0]+(pix[:,1:2]+.5)*(g[1]-g[0])/1024+(pix[:,0:1]+.5)*(g[2]-g[0])/1024-mean)/1000
        extra=np.tile([ev,cl-1,r['counts'][cl]/len(xy)],(len(xy),1))
        points.append(np.concatenate([xy,extra],1).astype(np.float32))
points=np.concatenate(points);points[:,4]/=counts.sum(1)[points[:,2].astype(int)]
points[:,4]/=points[:,4].mean()
data=torch.from_numpy(points).cuda();del points
ck=torch.load(args.base,map_location='cpu',weights_only=False,mmap=True)
config=dict(ck['config'],geo=True,geo_prior=True,geo_min=args.geo_min,prior_width=args.prior_width)
model=BrightNet(**config,pretrained=False);model.load_state_dict(ck['model'],strict=False)
model.event_damage_logprior.copy_(torch.from_numpy(np.log(counts/counts.sum(1,keepdims=True))))
head=model.geo_prior_net.cuda().train();emb=model.event.weight.detach().cuda();freq=model.geo_freq.cuda();prior=model.event_damage_logprior.cuda()
opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.01,fused=True)
start=time.time();print('Regional neural training:',len(data),'points',flush=True)
for step in range(args.steps):
    ix=torch.randint(len(data),(args.batch,),device='cuda');z=data[ix];xy=z[:,:2]+torch.randn_like(z[:,:2])*args.jitter;e=z[:,2].long();y=z[:,3].long();weight=z[:,4]
    phase=(xy[:,:,None]*freq[None,None,:]).flatten(1,2)
    feat=torch.cat([phase.sin(),phase.cos(),emb[e]],1).T[None,:,None,:]
    with torch.autocast('cuda',dtype=torch.bfloat16):out=head(feat)[0,:,0,:].T.float()+prior[e]
    loss=(F.cross_entropy(out,y,reduction='none')*weight).sum()/weight.sum()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    opt.param_groups[0]['lr']=.0015*(.1+.9*.5*(1+math.cos(math.pi*(step+1)/args.steps)))
    if (step+1)%500==0:print(step+1,float(loss),round(time.time()-start,1),flush=True)
head.cpu();model.eval()
torch.save({'model':model.state_dict(),'config':model.config,'step':args.steps,'regional_pretraining':True,'source':args.base},args.out)
print('saved',args.out,flush=True)
