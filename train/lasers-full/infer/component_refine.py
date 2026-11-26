"""Optional recovery of neural mask components using a trained crop classifier."""
import re
import cv2,numpy as np,torch
from crop_model import CropClassifier,FINE_CATEGORIES,object_crop
from mask_router import features

GROUPS={'airplane':FINE_CATEGORIES[:11],'plane':FINE_CATEGORIES[:11],'ship':FINE_CATEGORIES[11:19],'vehicle':FINE_CATEGORIES[19:],'small vehicle':FINE_CATEGORIES[19:],'large vehicle':FINE_CATEGORIES[20:]}

def supported(name):return name in FINE_CATEGORIES or name in GROUPS
def spatial_query(query):return bool(re.search(r'\b(left\w*|right\w*|top\w*|bottom\w*|upper\w*|lower\w*|north\w*|south\w*|east\w*|west\w*|above|below|between|beside|near|next|adjacent|closest|nearest|farthest)\b',query,re.I))

def gate_features(candidate,target,sem,original,proposal,categories):
 h,w=sem.shape;x1,y1,x2,y2=candidate['box'];bw=x2-x1;bh=y2-y1;area=float(candidate['region'].sum());present=float((original>0).sum());cx=(x1+x2)/2/w;cy=(y1+y2)/2/h
 values=[candidate['confidence'],candidate['background'],candidate['semantic_confidence'],candidate['overlap'],float(candidate['spatial']),area/(h*w),area/(present+1),bw/w,bh/h,cx,cy,bw/max(bh,1)]
 boxes=np.array(target.get('boxes',[]),np.float32)/1000
 if len(boxes):
  distance=np.sqrt(((boxes[:,0]+boxes[:,2])/2-cx)**2+((boxes[:,1]+boxes[:,3])/2-cy)**2);values.extend([float(distance.min()),float(distance.mean()),float(len(boxes))])
 else:values.extend([1,1,0])
 values.extend([float((proposal>0).sum())/(h*w),float((proposal&(original>0)).sum())/max((proposal>0).sum(),1)])
 return np.concatenate([np.array(values,np.float32),features(sem,original.astype(np.float32),target,categories,context=True)])

class ComponentRefiner:
 def __init__(self,checkpoint,device='cuda:0',gate_checkpoint=None,second_checkpoint=None,second_weight=.5):
  self.device=device;state=torch.load(checkpoint,map_location='cpu',weights_only=False);self.crop_size=state.get('args',{}).get('size',224);self.model=CropClassifier(pretrained=False,backbone=state.get('args',{}).get('backbone','dinov3')).to(device)
  self.model.load_state_dict(state['model']);self.model.eval();self.second=None;self.second_weight=second_weight
  if second_checkpoint:
   import json
   from pathlib import Path
   from crop_qwen import QwenCrop,CropCollator
   self.second=QwenCrop(adapter=second_checkpoint).to(device).eval();self.second_collate=CropCollator();self.second_size=json.load(open(Path(second_checkpoint)/'training_args.json'))['size']
  self.gate=None
  if gate_checkpoint:
   import joblib
   self.gate=joblib.load(gate_checkpoint);self.gate['model'].n_jobs=1
 @torch.inference_mode()
 def candidates(self,image,targets,sem,masks,max_overlap=.2):
  rgb=np.array(image);h,w=rgb.shape[:2];result=[];crops=[]
  for i,target in enumerate(targets):
   category=target['category']
   if not supported(category):continue
   n,labels,stats,_=cv2.connectedComponentsWithStats((sem[i]>.5).astype(np.uint8),8)
   for j in sorted(range(1,n),key=lambda j:-stats[j,4])[:256]:
    x,y,bw,bh,area=stats[j].tolist()
    if area<8 or area>.2*h*w or min(bw,bh)<2:continue
    region=labels[y:y+bh,x:x+bw]==j;coverage=float((masks[i][y:y+bh,x:x+bw][region]>0).mean())
    if coverage>max_overlap:continue
    probability=float(sem[i][y:y+bh,x:x+bw][region].mean());box=[x,y,x+bw,y+bh]
    result.append({'index':i,'category':category,'box':box,'region':region,'overlap':coverage,'semantic_confidence':probability,'spatial':spatial_query(target.get('_query','')),'query':target.get('_query','')});crops.append(object_crop(rgb,box,size=self.crop_size))
  second_probabilities=None
  if self.second is not None and result:
   probability_batches=[]
   for offset in range(0,len(result),16):
    batch=[(torch.from_numpy(object_crop(rgb,c['box'],size=self.second_size)).permute(2,0,1).float()/255,0) for c in result[offset:offset+16]];inputs,_=self.second_collate(batch);inputs={k:v.to(self.device) for k,v in inputs.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16):probability_batches.append(self.second(inputs).float().softmax(-1).cpu().numpy())
   second_probabilities=np.concatenate(probability_batches)
  for offset in range(0,len(crops),64):
   batch=torch.from_numpy(np.stack(crops[offset:offset+64])).permute(0,3,1,2).to(self.device).float()/255
   with torch.autocast('cuda',dtype=torch.bfloat16):probabilities=self.model(batch).float().softmax(-1).cpu().numpy()
   if second_probabilities is not None:probabilities=(1-self.second_weight)*probabilities+self.second_weight*second_probabilities[offset:offset+64]
   for record,prob in zip(result[offset:offset+64],probabilities):
    category=record['category'];indices=[FINE_CATEGORIES.index(c) for c in GROUPS.get(category,[category])]
    record['confidence']=float(prob[indices].sum());record['background']=float(prob[-1])
  return result
 def prune(self,image,targets,masks,threshold=.001):
  result=[mask.copy() for mask in masks]
  candidates=self.candidates(image,targets,[m.astype(np.float32) for m in masks],[np.zeros_like(m) for m in masks])
  for candidate in candidates:
   if candidate['confidence']>=threshold:continue
   x1,y1,x2,y2=candidate['box'];result[candidate['index']][y1:y2,x1:x2]&=(~candidate['region']).astype(np.uint8)
  return result
 def refine(self,image,targets,sem,masks,threshold=.7,max_overlap=.1,skip_spatial=True,semantic_threshold=0,sam_predictor=None):
  result=[mask.copy() for mask in masks]
  selected=[]
  for c in self.candidates(image,targets,sem,masks,max_overlap=max_overlap):
   if self.gate is None and (c['confidence']<threshold or c['semantic_confidence']<semantic_threshold or (skip_spatial and c['spatial'])):continue
   selected.append(c)
  if sam_predictor is not None and selected:
   proposal_targets=self.prompts(image,selected);refined=sam_predictor(image,proposal_targets)
   for c,target,probability in zip(selected,proposal_targets,refined):
    proposal=self.proposal_mask(probability,target).astype(np.uint8);i=c['index']
    if self.gate is not None:
     feat=gate_features(c,targets[i],sem[i],masks[i],proposal,self.gate['categories']);gain=float(self.gate['model'].predict(feat[None])[0])
     if gain<=self.gate['threshold']:continue
    result[i]|=proposal
  else:
   for c in selected:
    x1,y1,x2,y2=c['box'];result[c['index']][y1:y2,x1:x2]|=c['region'].astype(np.uint8)
  return result
 @staticmethod
 def prompts(image,candidates):
  w,h=image.size
  return [{'category':c['category'],'boxes':[[v*1000/(w if j%2==0 else h) for j,v in enumerate(c['box'])]],'_query':c.get('query','')} for c in candidates]
 @staticmethod
 def proposal_mask(probability,target):
  from mask_router import region_mask
  return (probability>.5)&region_mask(target,*probability.shape,.2)
