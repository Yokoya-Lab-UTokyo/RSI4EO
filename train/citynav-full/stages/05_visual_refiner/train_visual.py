import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import glob
import time
import json
import numpy as np
import torch
from model import VisualRefiner,density_loss,best_pixel
from common import DEV_SCENES
from train_prior import load_data

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=20);p.add_argument('--all',action='store_true');p.add_argument('--name',default='visual');p.add_argument('--batch',type=int,default=32);p.add_argument('--seed',type=int,default=22);p.add_argument('--no-vision',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
    data=load_data();gs=[];priors=[];sid=[];vs=[]
    for i,path in enumerate(sorted(glob.glob('/app/cache/geometry_*.npz'))):
        z=np.load(path);s=os.path.basename(path)[len('geometry_'):-4]
        gs.append(z['gsam']);priors.append(np.load(path.replace('geometry_','prior_').replace('.npz','.npy')))
        sid.append(np.full(len(z['ids']),i));vs.append(np.load('/app/cache/vision_'+s+'.npy'))
    data.update(gsam=np.concatenate(gs),prior=np.concatenate(priors),sid=np.concatenate(sid))
    trainids=np.arange(len(data['val'])) if a.all else np.flatnonzero(~data['val']);validids=np.flatnonzero(data['val'])
    data={k:torch.from_numpy(v) for k,v in data.items()};vision=torch.from_numpy(np.stack(vs)).cuda()
    with torch.inference_mode():prior_goals=best_pixel(data['prior'].float().cuda(),3.5).float().cpu()
    y,x=torch.meshgrid(torch.arange(80,device='cuda'),torch.arange(80,device='cuda'),indexing='ij');xx=x[None];yy=y[None]
    model=VisualRefiner().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.02)
    best=0
    def get(ids,training=False):
        b,l,t,g,gs,pr=[data[k][ids].cuda().float() for k in ['base','landmarks','text','goal','gsam','prior']]
        v=vision[data['sid'][ids].cuda()].float()
        centre=prior_goals[ids].cuda()
        if training:
            choose=torch.rand(len(ids),1,device='cuda')<.35
            centre=torch.where(choose,g,centre)+torch.randn_like(centre)*3
        radius=9.5
        mask=((xx-centre[:,0,None,None]).abs()<radius)&((yy-centre[:,1,None,None]).abs()<radius)
        # Include a strip of observations from the approach to the current viewpoint.
        st=torch.stack(((-b[:,0,0,0]*200)/5.125, b[:,1,0,0]*200/5.125),-1)
        st+=.5
        for k in [.25,.5,.75,1.]:
            c=centre*(1-k)+st*k
            mask|=((xx-c[:,0,None,None]).abs()<radius)&((yy-c[:,1,None,None]).abs()<radius)
        mask=mask[:,None].float()
        if training:
            if np.random.rand()<.2:mask=torch.ones_like(mask)
            if np.random.rand()<.15:v=v*0
            if np.random.rand()<.15:gs=gs*0
        if a.no_vision:v=v*0
        return b,l,t,g,v,gs,mask,pr
    for epoch in range(a.epochs):
        model.train();np.random.shuffle(trainids);losses=[];t0=time.time()
        opt.param_groups[0]['lr']=.0003*(.25+.75*.5*(1+np.cos(np.pi*epoch/a.epochs)))
        for i in range(0,len(trainids),a.batch):
            b,l,t,g,v,gs,mask,pr=get(trainids[i:i+a.batch],True);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):o=model(b,l,t,v,gs,mask,pr);loss=density_loss(o.float(),g,1.8)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();losses.append(loss.item())
        model.eval();pred=[];vl=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(validids),a.batch):
                b,l,t,g,v,gs,mask,pr=get(validids[i:i+a.batch]);o=model(b,l,t,v,gs,mask,pr).float();pred.append(best_pixel(o,3.5).cpu().float());vl.append(density_loss(o,g).item())
        dist=torch.linalg.vector_norm(torch.cat(pred)-data['goal'][validids],dim=1)*5.125;sr=(dist<=20).float().mean().item()
        print(json.dumps(dict(epoch=epoch,loss=np.mean(losses),val_loss=np.mean(vl),sr=sr,ne=dist.mean().item(),seconds=time.time()-t0)),flush=True)
        state=dict(state_dict=model.cpu().state_dict(),epoch=epoch,val_sr=sr,all=a.all)
        if sr>best or a.all:best=max(best,sr);torch.save(state,'artifacts/'+a.name+'.pt')
        torch.save(state,'artifacts/'+a.name+'_last.pt');model.cuda()

if __name__=='__main__':main()
