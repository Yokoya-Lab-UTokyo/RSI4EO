import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import json
import time
import glob
import numpy as np
import torch
from model import SpatialPrior,density_loss,best_pixel
from common import DEV_SCENES

def load_data():
    alltext=np.zeros((22001,4096),np.float32)
    for path in glob.glob('/app/cache/text_*.npz'):
        z=np.load(path);alltext[z['ids']]=z['features']
    out={k:[] for k in ['base','landmarks','goal','text','val','ids']}
    for path in sorted(glob.glob('/app/cache/geometry_*.npz')):
        z=np.load(path);s=os.path.basename(path)[len('geometry_'):-4];ids=z['ids']
        for k in ['base','landmarks','goal']:out[k].append(z[k])
        out['text'].append(alltext[ids]);out['val'].append(np.full(len(ids),s in DEV_SCENES));out['ids'].append(ids)
    return {k:np.concatenate(v) for k,v in out.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=35);p.add_argument('--batch',type=int,default=64);p.add_argument('--all',action='store_true');p.add_argument('--name',default='prior');p.add_argument('--seed',type=int,default=12);p.add_argument('--lr',type=float,default=.0004);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    t=time.time();data=load_data();print('loaded',time.time()-t,flush=True)
    trainids=np.flatnonzero(~data['val']) if not a.all else np.arange(len(data['val']))
    validids=np.flatnonzero(data['val'])
    data={k:torch.from_numpy(v) for k,v in data.items()}
    model=SpatialPrior().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.03)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    best=0
    def batch(ids):return [data[k][ids].cuda(non_blocking=True).float() for k in ['base','landmarks','text','goal']]
    for epoch in range(a.epochs):
        model.train();np.random.shuffle(trainids);losses=[]
        opt.param_groups[0]['lr']=a.lr*(.2+.8*.5*(1+np.cos(np.pi*epoch/a.epochs)))
        for i in range(0,len(trainids),a.batch):
            b,l,t,g=batch(trainids[i:i+a.batch]);opt.zero_grad(set_to_none=True)
            # Remove the absolute scene boundaries sometimes, to prevent scene identification.
            if np.random.rand()<.25:b[:,6:]=0
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(b,l,t);loss=density_loss(logits.float(),g)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();losses.append(loss.item())
        model.eval();pred=[];valid_loss=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(validids),a.batch):
                b,l,t,g=batch(validids[i:i+a.batch]);o=model(b,l,t).float();pred.append(best_pixel(o,3.5).float().cpu());valid_loss.append(density_loss(o,g).item())
        pred=torch.cat(pred);dist=torch.linalg.vector_norm(pred-data['goal'][validids],dim=1)*410/80
        sr=(dist<=20).float().mean().item();ne=dist.mean().item()
        print(json.dumps(dict(epoch=epoch,train_loss=np.mean(losses),val_loss=np.mean(valid_loss),sr=sr,ne=ne)),flush=True)
        state={'state_dict':model.cpu().state_dict(),'epoch':epoch,'val_sr':sr,'all':a.all,'seed':a.seed}
        if sr>best or a.all:
            best=max(best,sr);torch.save(state,'artifacts/'+a.name+'.pt')
        torch.save(state,'artifacts/'+a.name+'_last.pt');model.cuda()
    print('best',best,flush=True)

if __name__=='__main__':main()
