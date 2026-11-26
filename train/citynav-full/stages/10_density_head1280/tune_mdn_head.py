"""Frozen multimodal representations with a supervised continuous localization head."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse,json,time,shutil,math
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_vlm import CropDataset
from train_mdn import Collator,PREFIX
from vlm import VLM
from mdn import PointDensity,loss_density,log_density,predict_point

def main():
    p=argparse.ArgumentParser();p.add_argument('--adapter',default='artifacts/mdn4_disjoint');p.add_argument('--cache',default='/app/mdn_features.pt');p.add_argument('--extract',action='store_true');p.add_argument('--all',action='store_true');p.add_argument('--views',type=int,default=3);p.add_argument('--batch',type=int,default=24);p.add_argument('--epochs',type=int,default=35);p.add_argument('--name',default='mdn_head');p.add_argument('--coverage',type=float,default=0.);p.add_argument('--image-size',type=int,default=640);p.add_argument('--combine');p.add_argument('--repeat-new',type=int,default=1);p.add_argument('--category',choices=['building','vehicle','other']);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(88);np.random.seed(88)
    if a.extract:
        vlm=VLM(a.adapter);train=CropDataset(all_scenes=a.all,overlay=vlm.overlay,rich=vlm.rich,image_size=a.image_size)
        val=CropDataset(validation=True,overlay=vlm.overlay,rich=vlm.rich,image_size=a.image_size);data={};start=time.time()
        for split,ds,views in [('train',train,a.views),('val',val,1)]:
            hs=[];ys=[];vs=[];ss=[]
            for epoch in range(views):
                ds.epoch=epoch+7 if split=='train' else 0
                loader=DataLoader(ds,batch_size=a.batch,shuffle=False,num_workers=4,collate_fn=Collator(vlm.processor))
                with torch.inference_mode():
                    for i,(x,y,v,sides) in enumerate(loader):
                        x={k:v.cuda() for k,v in x.items()};h=vlm.model.model(**x,use_cache=False).last_hidden_state[:,-1]
                        hs.append(h.half().cpu());ys.append(y);vs.append(v);ss.extend(sides)
                        if i%100==0:print(json.dumps(dict(split=split,view=epoch,batch=i,elapsed=time.time()-start)),flush=True)
            data[split]=(torch.cat(hs),torch.cat(ys),torch.cat(vs),torch.tensor(ss))
        torch.save(data,a.cache);del vlm;torch.cuda.empty_cache()
    data=torch.load(a.cache,map_location='cpu',weights_only=False)
    if a.combine:
        previous=torch.load(a.combine,map_location='cpu',weights_only=False)
        data['train']=tuple(torch.cat([x]*a.repeat_new+[y],0) for x,y in zip(data['train'],previous['train']))
    if a.category:
        import glob,re
        from common import DEV_SCENES
        episodes=json.load(open('/app/data/train/episodes.json'))
        def category(target):
            if re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',target,re.I):return 'vehicle'
            if re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',target,re.I):return 'building'
            return 'other'
        for split in ['train','val']:
            categories=[]
            for path in sorted(glob.glob('/app/cache/geometry_*.npz')):
                scene=os.path.basename(path)[len('geometry_'):-4]
                if split=='val' and scene not in DEV_SCENES:continue
                if split=='train' and not a.all and scene in DEV_SCENES:continue
                categories.extend(category(episodes[int(i)]['target']) for i in np.load(path)['ids'])
            if split=='val':categories=categories[::8]
            n=len(data[split][0]);assert n%len(categories)==0,(split,n,len(categories))
            keep=torch.tensor([x==a.category for x in categories]*(n//len(categories)))
            data[split]=tuple(x[keep] for x in data[split])
            print(json.dumps(dict(category=a.category,split=split,n=int(keep.sum()))),flush=True)
    data={k:tuple(x.cuda() for x in v) for k,v in data.items()}
    hidden=data['train'][0].shape[-1];head=PointDensity(hidden=hidden).cuda()
    if os.path.isfile(a.adapter+'/head.pt'):head.load_state_dict(torch.load(a.adapter+'/head.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(head.parameters(),lr=.0001,weight_decay=.03);best=0;start=time.time()
    # Fixed quadrature points approximate probability inside the 20 m success disk.
    angle=torch.arange(48,device='cuda')*2.399963229728653
    radius=((torch.arange(48,device='cuda')+.5)/48).sqrt()
    disk=torch.stack((angle.cos()*radius,angle.sin()*radius),-1)
    for epoch in range(a.epochs):
        head.train();ids=torch.randperm(len(data['train'][0]),device='cuda');losses=[]
        for i in range(0,len(ids),512):
            j=ids[i:i+512];h,y,v,s=[x[j] for x in data['train']];opt.zero_grad(set_to_none=True);params=head(h)
            loss=loss_density(params,y,v)
            if a.coverage:
                points=y[:,None]+disk[None]*(20/s)[:,None,None]
                logmass=log_density(params,points).logsumexp(-1)-math.log(48)+torch.log(torch.pi*(20/s)**2)
                coverage=-logmass.clamp(max=0).mean();loss=(1-a.coverage)*loss+a.coverage*coverage
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2);opt.step();losses.append(loss.item())
        head.eval();errors=[]
        with torch.inference_mode():
            h,y,v,s=data['val']
            for i in range(0,len(h),128):
                params=head(h[i:i+128]);point,_=predict_point(params,s[i:i+128].tolist())
                errors.append(torch.linalg.vector_norm(point-y[i:i+128],dim=-1)*s[i:i+128])
        error=torch.cat(errors);sr=(error<=20).float().mean().item()
        print(json.dumps(dict(epoch=epoch,loss=float(np.mean(losses)),sr=sr,ne=error.mean().item(),elapsed=time.time()-start)),flush=True)
        if sr>best:
            best=sr;directory='artifacts/'+a.name;os.makedirs(directory,exist_ok=True)
            for file in ['adapter_model.safetensors','adapter_config.json']:shutil.copy2(a.adapter+'/'+file,directory+'/'+file)
            config=json.load(open(a.adapter+'/nav_config.json')) if os.path.isfile(a.adapter+'/nav_config.json') else dict(model='/opt/checkpoints/hf/Qwen3-VL-4B-Instruct',overlay=False)
            config.update(mode='mdn',prefix=PREFIX,head_hidden=hidden,image_size=a.image_size)
            json.dump(config,open(directory+'/nav_config.json','w'))
            if os.path.isfile(a.adapter+'/vision.pt'):shutil.copy2(a.adapter+'/vision.pt',directory+'/vision.pt')
            if os.path.isfile(a.adapter+'/text.pt'):shutil.copy2(a.adapter+'/text.pt',directory+'/text.pt')
            os.chmod(directory+'/adapter_model.safetensors',0o644)
            torch.save(head.cpu().state_dict(),directory+'/head.pt');head.cuda()

if __name__=='__main__':main()
