import os,json,random,csv
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


def compute_flow(x,mode='standard'):
    cv2.setNumThreads(1)
    a=cv2.resize(x[-1],(192,192),interpolation=cv2.INTER_AREA)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    if mode=='standard':lags=[2];weights=[1.]
    elif mode=='long':lags=[4];weights=[1.]
    elif mode=='average':lags=[2,4,6];weights=[.5,.3,.2]
    else:raise ValueError(mode)
    f=None
    for lag,weight in zip(lags,weights):
        b=cv2.resize(x[-1-lag],(192,192),interpolation=cv2.INTER_AREA)
        part=dis.calc(a,b,None)*(2*weight/lag)
        f=part if f is None else f+part
    f=cv2.GaussianBlur(f,(0,0),1.5)
    return np.ascontiguousarray(f.transpose(2,0,1))

class RadarDataset(Dataset):
    def __init__(self,split='train',data='/app/data/train',length=1000000,seed=0,motion=True,sampling='uniform',augment_scale=False,all_data=False,flow_mode='standard'):
        info=json.load(open(Path(__file__).parent/'split.json'))
        self.events=info[split]+(info['val'] if all_data and split=='train' else [])
        self.data=data
        self.split=split
        self.length=length if split=='train' else len(self.events)*3
        self.seed=seed
        self.motion=motion
        self.flow_mode=flow_mode
        self.augment_scale=augment_scale
        self.event_prob=None
        if sampling=='intense' and split=='train':
            stats=json.load(open(Path(__file__).parent/'event_stats.json'))
            weights=np.array([1+2*min(3,(stats[e][-1]/0.00073)**.5) for e in self.events])
            self.event_prob=weights/weights.sum()
        if sampling=='summer' and split=='train':
            months={row['event']:int(row['start_utc'][5:7]) for row in csv.DictReader(open(Path(data)/'events.csv'))}
            weights=np.array([2.5 if 6<=months[e]<=11 else 1. for e in self.events])
            self.event_prob=weights/weights.sum()
    def __len__(self):return self.length
    def __getitem__(self,i):
        if self.split=='train':
            rng=np.random.default_rng([self.seed,i])
            event=self.events[int(rng.integers(len(self.events))) if self.event_prob is None else int(rng.choice(len(self.events),p=self.event_prob))]
            start=int(rng.integers(25))
        else:
            event=self.events[i//3];start=(i%3)*12
        ev=np.load(f'{self.data}/events/{event}.npy',mmap_mode='r')
        a=np.array(ev[start:start+25])
        if self.split=='train':
            k=int(rng.integers(4));a=np.rot90(a,k,axes=(-2,-1))
            if rng.random()<.5:a=a[:,:,::-1]
            if self.augment_scale and rng.random()<.4:
                size=int(rng.integers(288,384));top=int(rng.integers(385-size));left=int(rng.integers(385-size))
                a=cv2.resize(np.ascontiguousarray(a[:,top:top+size,left:left+size].transpose(1,2,0)),(384,384),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
        a=np.ascontiguousarray(a)
        flow=compute_flow(a[:13],self.flow_mode) if self.motion else np.zeros((2,192,192),np.float32)
        return torch.from_numpy(a[:13]),torch.from_numpy(a[13:]),torch.from_numpy(flow)

class ForecastDataset(Dataset):
    def __init__(self,path,rank=0,world=1,motion=True,flow_mode='standard'):
        self.path=Path(path)
        self.files=sorted(self.path.glob('*.npy'))[rank::world]
        self.motion=motion
        self.flow_mode=flow_mode
    def __len__(self):return len(self.files)
    def __getitem__(self,i):
        p=self.files[i]
        x=np.load(p,allow_pickle=False)
        f=compute_flow(x,self.flow_mode) if self.motion else np.zeros((2,192,192),np.float32)
        return p.stem,torch.from_numpy(np.array(x)),torch.from_numpy(f)
