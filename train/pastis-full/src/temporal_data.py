"""Dated Sentinel-2 training data and deterministic seasonal compositing."""
import os, json, datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN=np.array([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639],np.float32)
STD=np.array([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299],np.float32)
TILES=['t30uxv','t31tfj','t31tfm','t32ulu']
START=datetime.date(2018,9,1)
def date_offsets(dates):
    return np.array([(datetime.datetime.strptime(str(d),'%Y%m%d').date()-START).days for d in dates],np.float32)
def normalize(x):
    return np.clip((x.astype(np.float32)-MEAN[None,:,None,None])/STD[None,:,None,None],-3,8)
def composite(x,dates,bins=18,version=1):
    """Local clear-sky weighted temporal composites, with the true acquisition dates."""
    centers=np.linspace(15,403,bins,dtype=np.float32)
    # Cloud likelihood from blue reflectance; spatially varying weights preserve field detail.
    x=x.astype(np.float32)
    quality=np.exp(-np.maximum(x[:,0]-900,0)/900) if version==1 else np.exp(-np.maximum(x[:,0]-.5*x[:,6]-500,0)/700)
    quality=np.maximum(quality,0.002)
    # Invalid observations cannot dominate clear-sky estimates.
    quality*=np.where(x[:,6]>0,1.0,0.05)
    ans=[]
    for c in centers:
        idx=np.argsort(np.abs(dates-c))[:(5 if version==1 else 7)]
        logw=-0.5*((dates[idx]-c)/(17 if version==1 else 10))**2
        if version!=1:logw-=logw.max()
        tw=np.exp(logw)
        tw=np.maximum(tw,1e-7)
        w=tw[:,None,None]*quality[idx]
        w=w/(w.sum(axis=0,keepdims=True)+1e-12)
        ans.append((x[idx]*w[:,None]).sum(axis=0))
    return np.stack(ans)

class TemporalDataset(Dataset):
    def __init__(self,root,ids,kind='utae',dates=24,augment=False,length=None,seed=0,cache=os.environ.get('PASTIS_CACHE','/app/cache'),bins=18,copy_paste=0,mosaic=0,composite_version=1,balanced=0,return_parcels=False,teacher_cache=''):
        self.root=Path(root); self.ids=ids; self.kind=kind; self.dates=dates
        self.augment=augment; self.length=length or len(ids);self.seed=seed;self.bins=bins
        self.composite_version=composite_version;self.season_cache=f'season{bins}'+('v2' if composite_version==2 else '')
        self.meta=json.load(open(self.root/'inputs/metadata.json'))
        self.offsets={i:date_offsets(self.meta[i]['dates']) for i in ids}
        self.tiles={i:TILES.index(self.meta[i]['tile']) for i in ids}
        self.labels={i:np.array(Image.open(self.root/'labels'/f'{i}.png')) for i in ids}
        self.cache=Path(cache)
        self.rng=None
        self.copy_paste=copy_paste
        self.mosaic=mosaic
        self.balanced=balanced
        self.return_parcels=return_parcels
        self.teacher_cache=Path(teacher_cache) if teacher_cache else None
        if self.teacher_cache is not None and mosaic:raise ValueError('Offline teachers require mosaic=0')
        self.tile_ids={tile:[pid for pid in ids if self.tiles[pid]==tile] for tile in range(4)}
        cnt=json.load(open(Path(__file__).parent/'experiments/label_counts.json'))
        counts=np.array([cnt[i][:19] for i in ids],dtype=np.float64)
        freq=counts.sum(0); freq=freq/freq.sum()
        rarity=(counts/counts.sum(1,keepdims=True)*np.minimum((freq.max()/freq)**0.5,8)).sum(1)
        self.prob=rarity/rarity.sum()
        self.class_ids={(tile,c):[pid for pid in ids if self.tiles[pid]==tile and cnt[pid][c]>64] for tile in range(4) for c in range(1,19)}
        self.class_all={c:[j for j,pid in enumerate(ids) if cnt[pid][c]>128] for c in range(1,19)}
    def __len__(self):return self.length
    def __getitem__(self,index):
        if self.rng is None:
            self.rng=np.random.default_rng(torch.initial_seed()%(2**32))
        rng=self.rng
        if self.augment:
            # Mostly uniform patches, with modest extra exposure to rare crops.
            k=int(rng.choice(len(self.ids),p=self.prob)) if rng.random()<0.35 else int(rng.integers(len(self.ids)))
            if self.balanced and rng.random()<self.balanced:
                candidates=self.class_all[int(rng.integers(1,19))]
                if candidates:k=int(rng.choice(candidates))
        else:k=index%len(self.ids)
        pid=self.ids[k]; d=self.offsets[pid]
        teacher=np.load(self.teacher_cache/f'{pid}.npy',mmap_mode='r')[5].astype(np.float32) if self.teacher_cache is not None else None
        if self.kind in ('season','smallseason','tcn','seasonpixel','seasonrecurrent','dino','dinolora'):
            p=self.cache/self.season_cache/f'{pid}.npy'
            if p.exists(): x=np.load(p).astype(np.float32)
            else:x=normalize(composite(np.load(self.root/'inputs'/f'S2_{pid}.npy'),d,self.bins,self.composite_version))
            d=np.linspace(15,403,self.bins,dtype=np.float32)
        else:
            raw=np.load(self.root/'inputs'/f'S2_{pid}.npy',mmap_mode='r')
            valid_dates=None
            if self.dates==0:
                n=int(rng.integers(max(20,int(len(d)*.75)),len(d)+1)) if self.augment else len(d)
                idx=np.sort(rng.choice(len(d),n,replace=False)) if n<len(d) else np.arange(len(d))
                valid_dates=n
                idx=np.concatenate([idx,np.zeros(64-n,dtype=int)])
            elif self.augment:
                if len(d)>=self.dates: idx=np.sort(rng.choice(len(d),self.dates,replace=False))
                else:idx=np.sort(rng.choice(len(d),self.dates,replace=True))
            else:idx=np.linspace(0,len(d)-1,self.dates).round().astype(int)
            x=normalize(raw[idx]);d=d[idx]
            if valid_dates is not None:d[valid_dates:]=-10000
        y=self.labels[pid].copy()
        if self.augment and self.mosaic and rng.random()<self.mosaic:
            ids=[pid]+list(rng.choice(self.tile_ids[self.tiles[pid]],3))
            mixed=np.empty_like(x);my=np.empty_like(y)
            cut=int(rng.integers(48,81));cut2=int(rng.integers(48,81))
            for source,(a,b,c,e) in zip(ids,[(0,cut,0,cut2),(cut,128,0,cut2),(0,cut,cut2,128),(cut,128,cut2,128)]):
                hh,ww=b-a,e-c;sy=int(rng.integers(129-hh));sx=int(rng.integers(129-ww))
                if self.kind in ('season','smallseason','tcn','seasonpixel','seasonrecurrent'):
                    xs=np.load(self.cache/self.season_cache/f'{source}.npy',mmap_mode='r')[:,:,sy:sy+hh,sx:sx+ww].astype(np.float32)
                else:
                    xs=normalize(np.load(self.root/'inputs'/f'S2_{source}.npy',mmap_mode='r')[idx,:,sy:sy+hh,sx:sx+ww])
                mixed[:,:,a:b,c:e]=xs;my[a:b,c:e]=self.labels[source][sy:sy+hh,sx:sx+ww]
            x,y=mixed,my
        if self.augment and self.copy_paste and self.kind!='dino' and rng.random()<self.copy_paste:
            import cv2
            cls=int(rng.integers(1,19));sources=self.class_ids[self.tiles[pid],cls]
            if sources:
                source=str(rng.choice(sources));ys=self.labels[source]
                n,regions,stats,_=cv2.connectedComponentsWithStats((ys==cls).astype(np.uint8),8)
                regions_ok=np.where((stats[1:,cv2.CC_STAT_AREA]>32)&(stats[1:,cv2.CC_STAT_AREA]<8000))[0]+1
                if len(regions_ok):
                    mask=regions==rng.choice(regions_ok)
                    if self.kind in ('season','smallseason','tcn','seasonpixel','seasonrecurrent'):xs=np.load(self.cache/self.season_cache/f'{source}.npy').astype(np.float32)
                    else:xs=normalize(np.load(self.root/'inputs'/f'S2_{source}.npy',mmap_mode='r')[idx])
                    dy,dx=rng.integers(-32,33,2)
                    xs=np.roll(xs,(dy,dx),axis=(-2,-1));mask=np.roll(mask,(dy,dx),axis=(0,1))
                    if dy>0:mask[:dy]=False
                    elif dy<0:mask[dy:]=False
                    if dx>0:mask[:,:dx]=False
                    elif dx<0:mask[:,dx:]=False
                    x[:,:,mask]=xs[:,:,mask];y[mask]=cls
                    if teacher is not None:
                        source_teacher=np.load(self.teacher_cache/f'{source}.npy',mmap_mode='r')[5].astype(np.float32)
                        source_teacher=np.roll(source_teacher,(dy,dx),axis=(-2,-1))
                        teacher[:,mask]=source_teacher[:,mask]
        aug=0
        if self.augment:
            aug=int(rng.integers(8))
            if aug>=4:x=x[...,::-1];y=y[:,::-1]
            x=np.rot90(x,aug%4,axes=(-2,-1));y=np.rot90(y,aug%4)
            if teacher is not None:
                if aug>=4:teacher=teacher[...,::-1]
                teacher=np.rot90(teacher,aug%4,axes=(-2,-1))
            if rng.random()<.5:
                # Very mild radiometric augmentation shared across the growing season.
                scale=rng.normal(1,.025,(1,10,1,1)).astype(np.float32)
                shift=rng.normal(0,.025,(1,10,1,1)).astype(np.float32)
                x=x*scale+shift
            if self.kind in ('season','smallseason','tcn','seasonpixel','seasonrecurrent','dino','dinolora') and rng.random()<.3:
                j=int(rng.integers(len(x))); x=x.copy();x[j]=x[max(0,j-1)]
            d=d+rng.normal(0,1.5)
        result=(torch.from_numpy(np.ascontiguousarray(x)),torch.from_numpy(d.astype(np.float32)),torch.tensor(self.tiles[pid]),torch.from_numpy(np.ascontiguousarray(y)).long())
        if self.kind in ('pixelmultidino','pixelmultinirdino','pixelmultidino2'):
            f=np.load(self.cache/{'pixelmultidino':'dinomulti','pixelmultinirdino':'dinomulti_nir','pixelmultidino2':'dinomulti2'}[self.kind]/f'{pid}.npy',mmap_mode='r')
            if aug>=4:f=f[...,::-1]
            f=np.ascontiguousarray(np.rot90(f,aug%4,axes=(-2,-1)))
            result=result+(torch.from_numpy(f.copy()),)
        elif self.kind in ('dino','utaedino','pixeldino'):
            f=np.load(self.cache/('dino512' if self.kind=='pixeldino' else 'dino')/f'{pid}.npy',mmap_mode='r')[aug].copy()
            result=result+(torch.from_numpy(f),)
        if teacher is not None:result=result+(torch.from_numpy(np.ascontiguousarray(teacher)),)
        if self.return_parcels:
            import cv2
            regions=np.zeros((128,128),np.int64);offset=0
            for cls in range(1,19):
                n,cc,stats,_=cv2.connectedComponentsWithStats((y==cls).astype(np.uint8),8)
                good=np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=16)+1
                mapping=np.zeros(n,np.int64);mapping[good]=np.arange(offset+1,offset+len(good)+1)
                regions+=mapping[cc];offset+=len(good)
            result=result+(torch.from_numpy(regions),)
        return result
