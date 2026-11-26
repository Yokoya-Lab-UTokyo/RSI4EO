"""Confidence features and a supervised stopping model. No inference-time fitting."""
import os
import numpy as np
import torch
from torch import nn
from common import DEV_SCENES,goal_pixel

@torch.inference_mode()
def confidence_features(logits,dense,prior,worlds,poses,gsam,mask,coarse,old_goals,stable,
                        vlm_scores,query_count,last_query,query_pose,step):
    n,h,w=logits.shape;device=logits.device
    xy=worlds-torch.as_tensor(poses[:,:2],device=device,dtype=torch.float32)[:,None,None]
    distance=torch.linalg.vector_norm(xy,dim=-1)
    close=distance<=20
    values=[torch.full((n,),step/20,device=device),torch.as_tensor(stable,device=device).clamp(0,5)/5,
            torch.as_tensor(query_count,device=device)/5,torch.as_tensor(step-last_query,device=device).clamp(0,10)/10,
            torch.linalg.vector_norm(torch.as_tensor(coarse-poses[:,:2],device=device),dim=-1)/100,
            torch.linalg.vector_norm(torch.as_tensor(query_pose-poses[:,:2],device=device),dim=-1).clamp(0,200)/100,
            mask[:,0].mean((1,2))]
    for score in [logits,dense,prior,vlm_scores]:
        p=score.float().flatten(1).softmax(1).reshape(n,h,w)
        mean=(p[...,None]*xy).sum((1,2));second=(p*distance.square()).sum((1,2))
        values.extend([(p*close).sum((1,2)),(p*mask[:,0]).sum((1,2)),
                       -(p*p.clamp_min(1e-12).log()).sum((1,2))/9,
                       mean[:,0]/100,mean[:,1]/100,torch.linalg.vector_norm(mean,dim=-1)/100,
                       (second-mean.square().sum(-1)).clamp_min(0).sqrt()/100,
                       p.flatten(1).max(1).values])
    for ch in range(gsam.shape[1]):
        score=gsam[:,ch]
        values.extend([(score*close).sum((1,2))/close.sum((1,2)).clamp_min(1),
                       (score*close).flatten(1).max(1).values,score.flatten(1).max(1).values])
    return torch.stack(values,-1).float().nan_to_num().clamp(-5,5)

class StopNet(nn.Module):
    def __init__(self,n_features,text_dim=4096):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n_features));self.register_buffer('std',torch.ones(n_features))
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Dropout(.4),nn.Linear(text_dim,64),nn.GELU(),nn.Dropout(.3))
        self.net=nn.Sequential(nn.Linear(n_features+64,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,features,text):
        f=((features-self.mean)/self.std).clamp(-6,6)
        return self.net(torch.cat((f,self.text(text)),1))

class Stopper:
    def __init__(self,path,threshold=.05):
        self.tree=None
        if path.endswith('.joblib'):
            import joblib
            self.tree=joblib.load(path);self.threshold=threshold
            return
        data=torch.load(path,map_location='cpu',weights_only=False)
        self.model=StopNet(data['n_features']).cuda().eval();self.model.load_state_dict(data['state_dict']);self.threshold=threshold
    @torch.inference_mode()
    def __call__(self,features,text):
        if self.tree is not None:
            f=features.cpu().numpy();prediction=self.tree.predict(f)
            return prediction>self.threshold
        p=self.model(features,text).sigmoid()
        return ((p[:,0]-p[:,1]>self.threshold)&(p[:,0]>.45)).cpu().numpy()

class DecisionRecorder:
    def __init__(self,directory,env):
        if not hasattr(env,'nav'):raise ValueError('Decision collection requires the local training simulator.')
        self.directory=directory;os.makedirs(directory,exist_ok=True)
        self.targets={e['episode_id']:np.asarray(e['goal'][:2]) for e in env.nav.episodes}
        self.scenes=env.info()['scenes']
    def start(self,episodes,text):
        self.episodes=episodes;self.text=text.float().cpu().numpy().astype(np.float16)
        self.features=[];self.ids=[];self.steps=[];self.labels=[];self.final=np.zeros(len(episodes),np.float32)
        self.maps=[];self.map_rows=[];self.goals=[]
    def add(self,features,ids,poses,step,actions,dense=None,vlm=None):
        offset=len(self.ids)
        self.features.append(features.float().cpu().numpy());self.ids.extend(ids);self.steps.extend([step]*len(ids))
        labels=[np.linalg.norm(self.targets[self.episodes[i]['episode_id']]-poses[k,:2])<=20 for k,i in enumerate(ids)]
        self.labels.extend(labels)
        for k,i in enumerate(ids):
            if actions[k].get('stop'):self.final[i]=labels[k]
        if dense is not None and step%2==0:
            selected=features[:,2]>.1
            if selected.any():
                d=dense[selected].float();d=(d-d.amax((1,2),keepdim=True)).clamp(-24,0)
                self.maps.append(torch.stack((d,vlm[selected]),1).cpu().numpy().astype(np.float16))
                for k in selected.nonzero().flatten().tolist():
                    ep=self.episodes[ids[k]];scene=self.scenes[ep['scene']]
                    self.map_rows.append(offset+k);self.goals.append(goal_pixel(dict(goal=self.targets[ep['episode_id']]),scene,dense.shape[-1]))
    def save(self,batch_number):
        np.savez_compressed(self.directory+'/batch_'+str(batch_number)+'.npz',features=np.concatenate(self.features),
            text=self.text,ids=np.asarray(self.ids),steps=np.asarray(self.steps),current=np.asarray(self.labels),
            final=self.final,episode_ids=np.asarray([e['episode_id'] for e in self.episodes]),
            val=np.asarray([e['scene'] in DEV_SCENES for e in self.episodes]))
        if self.maps:np.savez_compressed(self.directory+'/maps_'+str(batch_number)+'.npz',maps=np.concatenate(self.maps),rows=np.asarray(self.map_rows),goals=np.asarray(self.goals))

class FusionNet(nn.Module):
    def __init__(self,n_features,text_dim=4096):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n_features));self.register_buffer('std',torch.ones(n_features))
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Dropout(.4),nn.Linear(text_dim,64),nn.GELU(),nn.Dropout(.3))
        self.net=nn.Sequential(nn.Linear(n_features+64,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,features,text,maps):
        f=((features-self.mean)/self.std).clamp(-6,6)
        w=self.net(torch.cat((f,self.text(text)),1)).tanh()
        scale=torch.stack((1+.7*w[:,0],2+1.5*w[:,1]),-1)
        return (maps*scale[:,:,None,None]).sum(1),scale

class Fusion:
    def __init__(self,path):
        d=torch.load(path,map_location='cpu',weights_only=False)
        kind=d.get('mode')
        model_type=SpatialFusion if kind=='spatial' else FusionSelector if kind=='select' else FusionNet
        self.model=model_type(d['n_features']).cuda().eval();self.model.load_state_dict(d['state_dict'])
    @torch.inference_mode()
    def __call__(self,features,text,dense,vlm):
        d=(dense-dense.amax((1,2),keepdim=True)).clamp(-24,0)
        return self.model(features,text,torch.stack((d,vlm),1))[0]

class FusionSelector(nn.Module):
    def __init__(self,n_features,text_dim=4096):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n_features));self.register_buffer('std',torch.ones(n_features))
        self.register_buffer('weights',torch.tensor([[1.,w] for w in [0,.25,.5,.75,1,1.5,2,3,4,6,10]]+[[.5,1],[.5,2],[1.5,3]]))
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Dropout(.5),nn.Linear(text_dim,32),nn.GELU(),nn.Dropout(.3))
        self.net=nn.Sequential(nn.Linear(n_features+32,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,len(self.weights)))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.net[-1].bias.data[6]=1.
    def classify(self,features,text):
        f=((features-self.mean)/self.std).clamp(-6,6)
        return self.net(torch.cat((f,self.text(text)),1))
    def forward(self,features,text,maps):
        scale=self.weights[self.classify(features,text).argmax(-1)]
        return (maps*scale[:,:,None,None]).sum(1),scale

class SpatialFusion(nn.Module):
    def __init__(self,n_features,text_dim=4096):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n_features));self.register_buffer('std',torch.ones(n_features))
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Dropout(.5),nn.Linear(text_dim,64),nn.GELU())
        self.condition=nn.Sequential(nn.Linear(n_features+64,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,64*3))
        self.input=nn.Conv2d(4,64,1)
        self.layers=nn.ModuleList([nn.Conv2d(64,64,3,padding=d,dilation=d) for d in [1,2,4]])
        self.out=nn.Conv2d(64,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,features,text,maps):
        from torch.nn import functional as F
        m=maps.float();f=((features-self.mean)/self.std).clamp(-6,6)
        c=self.condition(torch.cat((f,self.text(text)),1)).reshape(-1,3,64,1,1)
        dense=m[:,0];vlm=m[:,1];baseline=dense+2*vlm
        x=F.gelu(self.input(torch.stack((dense/12,vlm/6,(dense-vlm)/12,baseline/24),1)))
        for i,layer in enumerate(self.layers):x=F.gelu(layer(x)+c[:,i])+x*.25
        correction=3*self.out(x)[:,0].tanh()
        return baseline+correction,torch.ones((len(m),2),device=m.device)
