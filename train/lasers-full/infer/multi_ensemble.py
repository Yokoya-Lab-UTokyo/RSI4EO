import numpy as np
from collections import Counter
from ensemble_core import same_class
from mask_router import features,region_mask

OPTIONS=[(.1,.3,.3,.3),(.25,.25,.25,.25),(.2,.4,.4,0),(.2,.4,0,.4),(.2,0,.4,.4),(.25,.75,0,0),(.25,0,.75,0),(.25,0,0,.75),(1,0,0,0),'median','union','gated',(.1,.45,.225,.225),(.1,.225,.45,.225),(.1,.225,.225,.45),(.4,.2,.2,.2),(.3,7/30,7/30,7/30),'pair_max','pair_mean']
DEFAULT=17

def align_many(sets):
 base=max(sets,key=len);targets=[dict(t) for t in base];indices=[]
 for current in sets:
  if len(current)==len(base):indices.append(list(range(len(base))));continue
  used=set();mapped=[]
  for t in base:
   matching=[j for j,u in enumerate(current) if j not in used and t['category']==u['category']];matching=matching or [j for j,u in enumerate(current) if j not in used and same_class(t['category'],u['category'])]
   j=matching[0] if matching else None;mapped.append(j)
   if j is not None:used.add(j)
  indices.append(mapped)
 for i,t in enumerate(targets):
  votes=Counter(current[index[i]]['category'] for current,index in zip(sets,indices) if index[i] is not None)
  category,count=votes.most_common(1)[0]
  if count>=2:t['category']=category
 return targets,indices

def multi_features(p,sources,target,source_targets,categories):
 vals=[]
 for s,t in zip(sources,source_targets):
  prompt={**(t or {'category':'','boxes':[]}),'_query':target.get('_query',''),'_target_count':target.get('_target_count',1)}
  vals.append(features(p,s,prompt,categories,context=True))
 for i,j in [(0,1),(0,2),(1,2)]:vals.append(features(sources[i],sources[j],target,categories)[:33])
 vals.append(np.array([float(t is not None and t['category']==target['category']) for t in source_targets],np.float32))
 return np.concatenate(vals)

def multi_mask(p,sources,target,source_targets,choice):
 option=OPTIONS[choice]
 if option=='median':prob=.2*p+.8*np.median(np.stack(sources),axis=0)
 elif option=='union':prob=.2*p+.8*np.maximum.reduce(sources)
 elif option in ['pair_max','pair_mean']:
  pairs=np.stack([.2*p+.4*sources[i]+.4*sources[j] for i,j in [(0,1),(0,2),(1,2)]])
  prob=np.maximum.reduce(pairs) if option=='pair_max' else pairs.mean(0)
 elif option=='gated':
  boxes=[b for t in source_targets if t for b in t['boxes']];return (p>.5)&region_mask({**target,'boxes':boxes},*p.shape,.2)
 else:prob=option[0]*p+sum(w*s for w,s in zip(option[1:],sources))
 return prob>.5

def choose(sem,source_masks,targets,sets,indices,categories,router=None):
 result=[]
 for i,target in enumerate(targets):
  p=sem[i];sources=[m[ix[i]] if ix[i] is not None else np.zeros_like(p) for m,ix in zip(source_masks,indices)];ts=[t[ix[i]] if ix[i] is not None else None for t,ix in zip(sets,indices)];choice=DEFAULT
  if router is not None:
   pred=router['model'].predict(multi_features(p,sources,target,ts,categories)[None])[0]
   if pred.max()>=router['margin']:choice=int(pred.argmax())
  result.append(multi_mask(p,sources,target,ts,choice).astype(np.uint8))
 return result
