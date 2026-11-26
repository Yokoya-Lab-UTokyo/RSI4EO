"""Combine the native mask probabilities of independently trained pipelines."""
import argparse,json,subprocess,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from pycocotools import mask as mu
from inference_utils import encode,write_predictions

def merge(members,shape,support=.2,member_weights=None):
    member_weights=np.asarray(member_weights if member_weights is not None else [1.]*len(members),np.float32)
    if len(member_weights)!=len(members) or np.any(member_weights<=0):raise ValueError('One positive weight per ensemble member is required')
    proposals=[]
    for member,(instances,arrays) in enumerate(members):
        for j,inst in enumerate(instances):
            proposals.append(dict(inst,member=member,box=arrays['boxes'][j],prob=arrays['p'+str(j)]))
    proposals.sort(key=lambda p:p['score'],reverse=True);result=[]
    while proposals and len(result)<150:
        anchor=proposals[0];ious=mu.iou([anchor['rle']],[p['rle'] for p in proposals],[0]*len(proposals))[0]
        indices=[0]
        for member in range(len(members)):
            if member==anchor['member']:continue
            options=[i for i,p in enumerate(proposals) if p['member']==member and ious[i]>.5]
            if options:indices.append(max(options,key=lambda i:ious[i]))
        group=[proposals[i] for i in indices];selected=set(indices);proposals=[p for i,p in enumerate(proposals) if i not in selected]
        present=np.asarray([member_weights[p['member']] for p in group])
        score=float(np.average([p['score'] for p in group],weights=present)*(1-support+support*present.sum()/member_weights.sum()))
        if len(group)==1:rle=anchor['rle']
        else:
            x0=min(int(p['box'][0]) for p in group);y0=min(int(p['box'][1]) for p in group);x1=max(int(p['box'][2]) for p in group);y1=max(int(p['box'][3]) for p in group)
            prob=np.zeros((y1-y0,x1-x0),np.float32);total=0.
            for p in group:
                x,y,xx,yy=map(int,p['box']);weight=max(.001,float(p['score']))**.5*member_weights[p['member']]
                probability=p['prob'].astype(np.float32)
                if p['prob'].dtype==np.uint8:probability/=255
                prob[y-y0:yy-y0,x-x0:xx-x0]+=probability*weight;total+=weight
            binary=(prob/total>.5).astype(np.uint8)
            n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
            if n>2:binary=(labels==1+np.argmax(stats[1:,4])).astype(np.uint8)
            if binary.sum()<5:continue
            full=np.zeros(shape,np.uint8);full[y0:y1,x0:x1]=binary;rle=encode(full)
        result.append({'score':score,'rle':rle})
    return result

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--profiles',required=True);p.add_argument('--quality');p.add_argument('--quality-weight',type=float,default=.25);p.add_argument('--support',type=float,default=.2);p.add_argument('--member-weights',nargs='+',type=float);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);a=p.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(0);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=True
    profiles=json.load(open(a.profiles));temporary=Path(a.output)/'.members';directories=[];start=time.time()
    for i,profile in enumerate(profiles):
        cfg=dict(profile)
        for key in ['kind','workers','overlap','visual_overlap','image_score_power','overlap_mode']:cfg.pop(key,None)
        directory=temporary/str(i);soft=directory/'soft';directories.append(directory);args=[]
        cfg['save_instance_soft']=str(soft)
        for key,value in cfg.items():
            if value is None or value is False:continue
            args.append('--'+key.replace('_','-'))
            if value is not True:args.extend([str(v) for v in value] if isinstance(value,list) else [str(value)])
        subprocess.run([sys.executable,'predict_combo_member.py','--input',a.input,'--output',str(directory),'--shard',str(a.shard),'--shards',str(a.shards)]+args,check=True)
    quality=None
    if a.quality:
        from quality_model import load_quality,score_masks
        quality=load_quality(a.quality)
    paths=sorted(Path(a.input).glob('*.jpg'))[a.shard::a.shards]
    for path in paths:
        image=cv2.imread(str(path));members=[]
        for directory in directories:
            instances=json.load(open(directory/(path.stem+'.json')))['instances']
            with np.load(directory/'soft'/(path.stem+'.npz')) as data:arrays={key:data[key] for key in data.files}
            members.append((instances,arrays))
        result=merge(members,image.shape[:2],a.support,a.member_weights)
        if quality is not None:
            values=score_masks(quality,image,result,4)
            for inst,value in zip(result,values):inst['score']*=max(.001,float(value))**a.quality_weight
        result.sort(key=lambda p:p['score'],reverse=True);kept=[]
        for inst in result:
            if kept and mu.iou([inst['rle']],[p['rle'] for p in kept],[0]*len(kept)).max()>.5:continue
            kept.append(inst)
            if len(kept)>=100:break
        write_predictions(Path(a.output)/(path.stem+'.json'),kept)
        for directory in directories:
            (directory/(path.stem+'.json')).unlink();(directory/'soft'/(path.stem+'.npz')).unlink()
    print(f'Pipeline ensemble shard {a.shard}: wrote {len(paths)} in {time.time()-start:.1f}s',flush=True)
if __name__=='__main__':main()
