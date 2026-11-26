import re
import numpy as np,cv2
CANDIDATES=[(0,-1),(.25,-1),(.4,-1),(.5,-1),(.6,-1),(.8,-1),(1,-1),(0,.2),(.25,.2),(.5,.2)]
EXTENDED_CANDIDATES=CANDIDATES+[(w,-1,threshold) for w in [0,.5,.8,1] for threshold in [.35,.65]]+[(.8,-1,.5,mode) for mode in ['close','open','dilate','erode']]
def region_mask(target,h,w,margin=.2):
 region=np.zeros((h,w),bool)
 if not target['boxes']:return np.ones_like(region)
 for b in target['boxes']:
  x1,y1,x2,y2=b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000;mx=max(5,(x2-x1)*margin);my=max(5,(y2-y1)*margin)
  region[max(0,int(y1-my)):min(h,int(y2+my+1)),max(0,int(x1-mx)):min(w,int(x2+mx+1))]=True
 return region

def features(sem,sam,target,categories,context=False):
 # All features are computed separately from this query's neural predictions.
 p=cv2.resize(sem.astype(np.float32),(256,256));s=cv2.resize(sam.astype(np.float32),(256,256));pm=p>.5;sm=s>.5;reg=region_mask(target,256,256);vals=[]
 for a in [p,s]:
  vals.extend([float(a.mean()),float(a.max()),float(a.std()),float((a>.1).mean()),float((a>.3).mean()),float((a>.5).mean()),float((a>.7).mean()),float((a>.9).mean()),float((a*(1-a)).mean())])
 inter=(pm&sm).sum();union=(pm|sm).sum();pa=pm.sum();sa=sm.sum()
 vals.extend([inter/max(union,1),inter/max(pa,1),inter/max(sa,1),np.log((pa+1)/(sa+1)),float(p[sm].mean()) if sm.any() else 0,float(s[pm].mean()) if pm.any() else 0,float((pm&reg).sum()/max(pa,1)),float((sm&reg).sum()/max(sa,1)),float(reg.mean()),len(target['boxes'])/24])
 b=np.array(target['boxes'],np.float32)
 if len(b):
  areas=np.maximum(b[:,2]-b[:,0],0)*np.maximum(b[:,3]-b[:,1],0)/1e6;span=(b[:,2].max()-b[:,0].min())*(b[:,3].max()-b[:,1].min())/1e6
  vals.extend([float(areas.sum()),float(areas.max()),float(areas.min()),float(span),float(np.median(areas))])
 else:vals.extend([0]*5)
 cat=np.zeros(len(categories),np.float32)
 if target['category'] in categories:cat[categories.index(target['category'])]=1
 result=np.concatenate([np.array(vals,np.float32),cat])
 if context:
  query=target.get('_query','').lower();name=target['category'].lower();words=re.findall(r'\w+',query)
  aliases={'airplane':['plane','aircraft'],'plane':['airplane','aircraft'],'small car':['car','vehicle'],'small vehicle':['car','vehicle'],'large vehicle':['vehicle','truck'],'ship':['boat','vessel'],'soccer ball field':['football','soccer'],'football field':['football','soccer'],'baseball diamond':['baseball'],'baseball field':['baseball']}
  named=any(re.search(r'\b'+re.escape(term)+r's?\b',query) for term in [name]+aliases.get(name,[]))
  extra=[len(words)/100,len(query)/500,float(named),float('?' in query),target.get('_target_count',1)/5,float(any(w in words for w in ['all','every','each'])),float(any(w in words for w in ['left','right','top','bottom','upper','lower','north','south','east','west'])),float(any(w in words for w in ['between','near','beside','next','adjacent'])),float(any(w in words for w in ['where','which','what'])),float(any(w in words for w in ['and','both','also']))]
  result=np.concatenate([result,np.array(extra,np.float32)])
 return result

def candidate_mask(p,s,target,index,candidates=None):
 spec=(CANDIDATES if candidates is None else candidates)[index];weight,margin=spec[:2];threshold=spec[2] if len(spec)>2 else .5;mask=(p*(1-weight)+s*weight)>threshold
 if margin>=0:mask&=region_mask(target,*p.shape,margin)
 if len(spec)>3:
  kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3));op={'close':cv2.MORPH_CLOSE,'open':cv2.MORPH_OPEN,'dilate':cv2.MORPH_DILATE,'erode':cv2.MORPH_ERODE}[spec[3]];mask=cv2.morphologyEx(mask.astype(np.uint8),op,kernel)>0
 return mask
