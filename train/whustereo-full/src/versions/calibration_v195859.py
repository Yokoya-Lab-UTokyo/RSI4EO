"""A trained per-pair calibration network for LiDAR/image disparity offsets.
The network uses frozen satellite features and statistics of the neural disparity.
Its training normalization is fixed in the checkpoint; inference never updates it.
"""
import numpy as np
import torch
import torch.nn as nn

QUANTILES=np.array([0,1,5,10,20,30,40,50,60,70,80,90,95,99,100])

def pair_stats(pred,left_raw,right_raw):
    stats=[np.percentile(pred,QUANTILES)/16.,np.array([pred.mean()/16,pred.std()/16])]
    for raw in (left_raw,right_raw):
        stats+=[np.percentile(raw,[1,5,25,50,75,95,99])/1000.,np.array([raw.mean()/1000,raw.std()/1000])]
    # Local depth discontinuities help distinguish flat ground from mountain/urban scenes.
    stats+=[np.percentile(np.abs(np.diff(pred,axis=0)),[50,80,95,99])/8.,np.percentile(np.abs(np.diff(pred,axis=1)),[50,80,95,99])/8.]
    return np.concatenate(stats).astype(np.float32)

def dino_stats(feat):
    z=np.asarray(feat,dtype=np.float32)
    return np.concatenate([z.mean((1,2)),z.std((1,2))]).astype(np.float32)

class Calibration(nn.Module):
    def __init__(self,dim=4139,hidden=128,equivariant=False):
        super().__init__();self.config=dict(dim=dim,hidden=hidden,equivariant=equivariant);self.equivariant=equivariant;self.semantic_dim=dim-43
        self.register_buffer('center',torch.zeros(dim));self.register_buffer('spread',torch.ones(dim))
        self.semantic=nn.Sequential(nn.Linear(self.semantic_dim,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(.25),nn.Linear(hidden,64),nn.GELU())
        self.numeric=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
        self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
        self.city=nn.Linear(64,4)
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def transform(self,x):
        if self.equivariant:
            median=x[:,self.semantic_dim+7].clone();x=x.clone();x[:,self.semantic_dim:self.semantic_dim+16]-=median[:,None]
            return x,median*16
        return x,x.new_zeros(x.shape[0])
    def forward(self,x,return_city=False):
        x,offset=self.transform(x)
        x=((x-self.center)/self.spread).clamp(-10,10)
        sem=self.semantic(x[:,:self.semantic_dim]);num=self.numeric(x[:,self.semantic_dim:]);bias=self.head(torch.cat([sem,num],1)).squeeze(1)-offset
        return (bias,self.city(sem)) if return_city else bias

class CalibrationEnsemble(nn.Module):
    def __init__(self,models):
        super().__init__();self.models=nn.ModuleList(models)
    def forward(self,x):return torch.stack([m(x) for m in self.models]).mean(0)

def load_calibration(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    states=ck.get('ensemble',[ck]);models=[]
    for state in states:
        model=Calibration(**state['config']).to(device).eval();model.load_state_dict(state['model']);models.append(model)
    return CalibrationEnsemble(models).eval() if len(models)>1 else models[0]

class Calibrator:
    def __init__(self,path,device):
        self.model=load_calibration(path,device);self.device=device
        from dino_features import DinoFeatures
        self.encoder=DinoFeatures().to(device).eval()
    @torch.inference_mode()
    def __call__(self,pred,left_normalized,left_raw,right_raw,features=None):
        feat=self.encoder(left_normalized)[0].to(torch.float16).float().cpu().numpy() if features is None else features
        vec=np.concatenate([dino_stats(feat),pair_stats(pred,left_raw,right_raw)])
        correction=self.model(torch.from_numpy(vec)[None].to(self.device)).item()
        return pred+correction,correction
