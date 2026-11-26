"""Combine independently generated localizations for the same input query."""
import numpy as np
from mask_router import features,region_mask

OPTIONS=[(1,0,0),(0,1,0),(0,0,1),(.25,.75,0),(.25,0,.75),(0,.5,.5),(.2,.4,.4),(.1,.45,.45),(.2,.6,.2),(.2,.2,.6),'union','union_blend','intersection','gated_semantic']
DEFAULT=6
ALIASES=[{'plane','airplane'},{'small car','small vehicle'},{'baseball field','baseball diamond'},{'football field','soccer ball field'}]

def same_class(a,b):return a==b or any(a in group and b in group for group in ALIASES)

def align(primary,secondary):
 base=primary if len(primary)>=len(secondary) else secondary
 def mapping(other):
  if len(other)==len(base):return list(range(len(base)))
  used=set();indices=[]
  for target in base:
   exact=[j for j,t in enumerate(other) if j not in used and t['category']==target['category']]
   related=[j for j,t in enumerate(other) if j not in used and same_class(t['category'],target['category'])]
   candidates=exact or related;j=candidates[0] if candidates else None;indices.append(j)
   if j is not None:used.add(j)
  return indices
 return [dict(t) for t in base],mapping(primary),mapping(secondary)

def ensemble_features(p,s1,s2,target,t1,t2,categories):
 q=target.get('_query','');n=target.get('_target_count',1)
 t1={**(t1 or {'category':'','boxes':[]}),'_query':q,'_target_count':n};t2={**(t2 or {'category':'','boxes':[]}),'_query':q,'_target_count':n}
 first=features(p,s1,t1,categories,context=True);second=features(p,s2,t2,categories,context=True)
 agreement=features(s1,s2,target,categories)[:33]
 flags=np.array([float(t1['category']==t2['category']),float(same_class(t1['category'],t2['category'])),float(t1['category']==target['category']),float(t2['category']==target['category'])],np.float32)
 return np.concatenate([first,second,agreement,flags])

def ensemble_mask(p,s1,s2,target,t1,t2,index):
 spec=OPTIONS[index]
 if spec=='union':prob=np.maximum(s1,s2)
 elif spec=='union_blend':prob=.25*p+.75*np.maximum(s1,s2)
 elif spec=='intersection':prob=np.minimum(s1,s2)
 elif spec=='gated_semantic':
  combined={**target,'boxes':(t1 or {}).get('boxes',[])+(t2 or {}).get('boxes',[])}
  return (p>.5)&region_mask(combined,*p.shape,.2)
 else:
  wp,w1,w2=spec;prob=wp*p+w1*s1+w2*s2
 return prob>.5

def choose_masks(sem,primary_masks,secondary_masks,targets,primary,secondary,indices1,indices2,categories,router=None):
 result=[]
 for i,target in enumerate(targets):
  j=indices1[i];k=indices2[i];p=sem[i];s1=primary_masks[j] if j is not None else np.zeros_like(p);s2=secondary_masks[k] if k is not None else np.zeros_like(p);t1=primary[j] if j is not None else None;t2=secondary[k] if k is not None else None
  choice=DEFAULT
  if router is not None:
   improvements=router['model'].predict(ensemble_features(p,s1,s2,target,t1,t2,categories)[None])[0]
   if improvements.max()>=router['margin']:choice=int(improvements.argmax())
  elif j is None:choice=4
  elif k is None:choice=3
  result.append(ensemble_mask(p,s1,s2,target,t1,t2,choice).astype(np.uint8))
 return result
