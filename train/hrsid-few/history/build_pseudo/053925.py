"""Select neural teacher masks for self-training on the supplied unlabeled images."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from pycocotools import mask as mu
p=argparse.ArgumentParser();p.add_argument('--pred',required=True);p.add_argument('--seg');p.add_argument('--soft');p.add_argument('--out',required=True);p.add_argument('--threshold',type=float,default=.7);p.add_argument('--min-quality',type=float,default=.8);p.add_argument('--max-uncertain',type=float,default=1.);p.add_argument('--agreement',type=float,default=.35);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);nimages=0;nships=0;counts={};areas=[]
for path in sorted(Path(a.pred).glob('*.json')):
    preds=json.load(open(path))['instances'];label=np.zeros((800,800),np.uint16);conf=[];uncertain=0;seg=None
    if a.seg and (Path(a.seg)/path.name).exists():seg=json.load(open(Path(a.seg)/path.name))['instances']
    for pred in sorted(preds,key=lambda x:x['score']):
        score=pred['score'];quality=pred.get('quality',1);mask_conf=pred.get('mask_confidence',1)
        if score<a.threshold or quality<a.min_quality or mask_conf<.8:
            if score>.15 and quality>.5:uncertain+=1
            continue
        if seg:
            overlaps=mu.iou([pred['rle']],[s['rle'] for s in seg],[0]*len(seg))[0];agreement=overlaps.max()
            # Require a second architecture to support lower confidence pseudo-labels.
            if score<.9 and agreement<a.agreement:uncertain+=1;continue
        m=mu.decode(pred['rle']);area=m.sum()
        if area<8:continue
        conf.append(float(score*quality));label[m>0]=len(conf);areas.append(int(area))
    if not conf or uncertain>max(2,len(conf)*a.max_uncertain):continue
    extra={}
    if a.soft and (Path(a.soft)/(path.stem+'.npz')).exists():extra['soft']=np.load(Path(a.soft)/(path.stem+'.npz'))['soft']
    np.savez_compressed(out/(path.stem+'.npz'),label=label,confidence=np.asarray(conf,np.float32),**extra)
    nimages+=1;nships+=len(conf);scene=path.stem.split('_')[0];counts[scene]=counts.get(scene,0)+len(conf)
summary={'n_images':nimages,'n_ships':nships,'n_scenes':len(counts),'ships_per_scene':counts,'area_percentiles':np.percentile(areas,[0,10,25,50,75,90,99,100]).tolist() if areas else [],'parameters':vars(a)}
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
