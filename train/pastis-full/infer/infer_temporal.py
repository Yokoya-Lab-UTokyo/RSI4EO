"""Portable inference: dated temporal networks and seasonal networks, ensemble and D4 TTA."""
import os,json,argparse,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from temporal_data import date_offsets,normalize,composite,TILES
from networks import build_model,load_weights
class InputDataset(Dataset):
    def __init__(self,root,ids,needs):
        self.root=Path(root);self.ids=ids;self.needs=needs
        self.meta=json.load(open(self.root/'metadata.json'))
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        pid=self.ids[i];m=self.meta[pid];d=date_offsets(m['dates'])
        raw=np.load(self.root/f'S2_{pid}.npy')
        data={}
        for k,v in self.needs.items():
            if k.startswith('season'):
                x=normalize(composite(raw,d,v,2 if k.endswith('v2') else 1));dd=np.linspace(15,403,v,dtype=np.float32)
            else:
                idx=np.arange(len(d)) if v==0 else np.linspace(0,len(d)-1,v).round().astype(int)
                x=normalize(raw[idx]);dd=d[idx]
            data[k]=(torch.from_numpy(x),torch.from_numpy(dd))
        return pid,data,TILES.index(m['tile'])
def transform(x,k):
    if k>=4:x=x.flip(-1)
    return torch.rot90(x,k%4,(-2,-1))
def inverse(x,k):
    x=torch.rot90(x,-(k%4),(-2,-1))
    return x.flip(-1) if k>=4 else x
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='ensemble.json');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1)
    ap.add_argument('--ids',default='');ap.add_argument('--save-probs',action='store_true');ap.add_argument('--device',default='cuda')
    args=ap.parse_args();torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.load(open(args.config));out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    models=[];needs={};corrector=None
    if cfg.get('corrector'):
        from ensemble_corrector import EnsembleCorrector
        cc=torch.load(cfg['corrector']['path'],map_location='cpu',weights_only=False);corrector_families=cc['config']['families']
        corrector=EnsembleCorrector(len(corrector_families),cc['config']['width'],cc['config']['spatial'],cc['config'].get('linear',False),cc['config'].get('use_season',True))
        corrector.load_state_dict(cc['model']);corrector.to(args.device).eval();needs['season18']=18
        missing=set(corrector_families)-{s.get('family') for s in cfg['models']}
        if missing:raise ValueError('Missing corrector input families: '+str(missing))
    for spec in cfg['models']:
        ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
        print(f"rank {args.rank}: loaded {spec['path']} (step {ck.get('step')})",flush=True)
        model=build_model(ck['config']);load_weights(model,ck['model']);model.to(args.device).eval()
        kind='season' if ck['config']['kind'] in ('season','dino','dinolora','smallseason','tcn','seasonpixel','seasonrecurrent') else 'raw';n=ck['config']['bins'] if kind=='season' else spec.get('dates',40)
        key=kind+str(n)+('v2' if kind=='season' and ck['config'].get('composite_version',1)==2 else '');needs[key]=n
        extra_key=None
        if ck['config']['kind'] in ('utaedino','pixeldino','pixelmultidino','pixelmultinirdino','pixelmultidino2'):extra_key='season18';needs[extra_key]=18
        models.append((model,key,spec.get('weight',1),spec.get('tta',cfg.get('tta',[0,2])),extra_key,spec.get('scales',[128]),spec.get('tiles'),spec.get('family')))
    from collections import Counter
    feature_counts=Counter(model.feature_signature for model,*_ in models if getattr(model,'transformed_features',False) and not getattr(model,'canonical_features',False))
    ids=sorted(p.name[3:-4] for p in Path(args.input).glob('S2_*.npy'))
    if cfg.get('slic') or cfg.get('bilateral') or cfg.get('meanfield'):needs['season18']=18
    if args.ids:ids=json.load(open(args.ids))
    ids=ids[args.rank::args.world]
    ds=InputDataset(args.input,ids,needs)
    dl=DataLoader(ds,batch_size=1,num_workers=4,pin_memory=True,prefetch_factor=2)
    start=time.time()
    for i,(pid,data,tile) in enumerate(dl):
        tile=tile.to(args.device);prob=None;total=0;feature_cache={};family_sums={};family_weights={}
        for model,key,weight,tta,extra_key,scales,tiles,family in models:
            if tiles is not None and int(tile[0]) not in tiles:continue
            if isinstance(weight,list):weight=torch.tensor(weight,device=args.device,dtype=torch.float32)[None,:,None,None]
            x,d=data[key];x=x.to(args.device);d=d.to(args.device)
            canonical=None
            if getattr(model,'canonical_features',False):
                signature=model.feature_signature
                if signature not in feature_cache:
                    with torch.autocast('cuda',dtype=torch.bfloat16):feature_cache[signature]=model.extract(data[extra_key][0].to(args.device))
                canonical=feature_cache[signature]
            for size in scales:
                xx=x if size==128 else F.interpolate(x.flatten(0,1),size=(size,size),mode='bilinear',align_corners=False).unflatten(0,x.shape[:2])
                for k in tta:
                    extra={'composites':transform(data[extra_key][0].to(args.device),k)} if extra_key else {}
                    if canonical is not None:extra={'features':transform(canonical,k)}
                    elif getattr(model,'transformed_features',False) and feature_counts[model.feature_signature]>1:
                        feature_key=(model.feature_signature,extra_key or key,size,k)
                        if feature_key not in feature_cache:
                            source=extra['composites'] if extra_key else transform(xx,k)
                            with torch.autocast('cuda',dtype=torch.bfloat16):feature_cache[feature_key]=model.extract(source)
                        extra={'features':feature_cache[feature_key]}
                    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(transform(xx,k),d,tile,**extra)
                    z=inverse(z.float(),k)
                    if z.shape[-1]!=128:z=F.interpolate(z,size=(128,128),mode='bilinear',align_corners=False)
                    z=z.softmax(1);ww=weight/(len(tta)*len(scales))
                    prob=z*ww if prob is None else prob+z*ww;total+=ww
                    if corrector is not None and family in corrector_families:
                        family_sums[family]=family_sums.get(family,0)+z*ww
                        family_weights[family]=family_weights.get(family,0)+ww
        prob/=total
        if cfg.get('meanfield'):meanfield_unary=prob.clone()
        if cfg.get('slic'):
            from postprocess import smooth_probabilities
            prob_np=smooth_probabilities(prob[0].cpu().numpy(),data['season18'][0][0].numpy(),**cfg['slic'])
            prob=torch.from_numpy(prob_np.astype(np.float32)).to(args.device)[None]
        if cfg.get('bilateral'):
            from postprocess import bilateral_probabilities
            prob=bilateral_probabilities(prob,data['season18'][0].to(args.device),**cfg['bilateral'])
        if 'class_bias' in cfg:
            prob*=torch.tensor(cfg['class_bias'],device=prob.device)[None,:,None,None]
        if cfg.get('meanfield'):
            from postprocess import meanfield_probabilities
            settings=dict(cfg['meanfield']);amount=settings.pop('mix',.25)
            if 'class_bias' in cfg:meanfield_unary*=torch.tensor(cfg['class_bias'],device=prob.device)[None,:,None,None]
            q=meanfield_probabilities(meanfield_unary,data['season18'][0].to(args.device),**settings)
            prob=prob/prob.sum(1,keepdim=True)*(1-amount)+q*amount
        if corrector is not None:
            family_prob=torch.stack([family_sums[f]/family_weights[f] for f in corrector_families],1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,delta,_=corrector(family_prob,data['season18'][0].to(args.device),tile,base=prob,return_delta=True)
            prob=prob*torch.exp(delta*cfg['corrector'].get('strength',.5))
        mask=prob.argmax(1)[0].byte().cpu().numpy()
        mask_path=out/f'{pid[0]}.png';mask_tmp=out/f'{pid[0]}.png.tmp'
        Image.fromarray(mask).save(mask_tmp,format='PNG');os.replace(mask_tmp,mask_path)
        if args.save_probs:
            probability_path=out/f'{pid[0]}.npy';probability_tmp=out/f'{pid[0]}.npy.tmp'
            with probability_tmp.open('wb') as f:np.save(f,prob[0].cpu().numpy().astype(np.float16))
            os.replace(probability_tmp,probability_path)
        if (i+1)%25==0:print(f'rank {args.rank}: {i+1}/{len(ids)} in {time.time()-start:.1f}s',flush=True)
    print(f'rank {args.rank}: wrote {len(ids)} masks in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
