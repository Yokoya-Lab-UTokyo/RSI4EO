"""Public-input geometry and language preprocessing shared by training and inference."""
from __future__ import annotations
import re
import difflib
import numpy as np
import cv2

GRID = 80
METRES = 410.0
MAX_LM = 4
DEV_SCENES = ['birmingham_block_4', 'cambridge_block_18', 'cambridge_block_28', 'cambridge_block_9']

def normalize(s):
    s=s.lower().replace('&',' and ')
    s=re.sub(r"[^a-z0-9 ]",' ',s)
    s=re.sub(r'\b(rd|st|ave|ln)\b',lambda m:{'rd':'road','st':'street','ave':'avenue','ln':'lane'}[m[0]],s)
    return ' '.join(s.split())

def name_score(a,b):
    a,b=normalize(a),normalize(b)
    if a==b:return 1.
    if not a or not b:return 0.
    score=difflib.SequenceMatcher(None,a,b).ratio()
    if a in b or b in a:score=max(score,0.9*min(len(a),len(b))/max(len(a),len(b))+.1)
    aa,bb=set(a.split()),set(b.split())
    score=max(score,2*len(aa&bb)/(len(aa)+len(bb))*.98)
    return score

def match_landmarks(ep, scene):
    result=[]
    available=scene['landmarks']
    for wanted in ep['landmarks']:
        if not available:continue
        scores=[name_score(wanted,lm['name']) for lm in available]
        i=int(np.argmax(scores))
        if any(x['index']==i for x in result):continue
        lm=available[i]
        result.append(dict(name=lm['name'],wanted=wanted,contour=lm['contour'],score=scores[i],index=i))
    if not result:
        desc=normalize(ep['description'])
        for i,lm in enumerate(available):
            if normalize(lm['name']) in desc:
                result.append(dict(**lm,wanted=lm['name'],score=1.,index=i))
    return result[:MAX_LM]

def anonymous_description(ep, lms,rich=False):
    desc=ep['description']
    if rich:
        for i,lm in enumerate(lms):
            wanted=lm['wanted'];name=lm['name'];replacement=f'Landmark {i+1}'
            if re.search(re.escape(name),wanted,re.I):
                replacement=re.sub(re.escape(name),replacement,wanted,flags=re.I)
            desc=re.sub(re.escape(wanted),replacement,desc,flags=re.I)
            desc=re.sub(re.escape(name),f'Landmark {i+1}',desc,flags=re.I)
        return desc
    replacements=[]
    for i,lm in enumerate(lms):
        for name in [lm['wanted'],lm['name']]:
            replacements.append((name,f'Landmark {i+1}'))
    for name,repl in sorted(replacements,key=lambda x:-len(x[0])):
        desc=re.sub(re.escape(name),repl,desc,flags=re.I)
    return desc

def language_prompt(ep, scene):
    lms=match_landmarks(ep,scene)
    desc=anonymous_description(ep,lms)
    # Landmark proper names are excluded from the learned text representation.
    types=[]
    for i,lm in enumerate(lms):
        n=normalize(lm['name'])
        kind='road' if re.search(r'\b(road|street|lane|drive|way|passage|avenue)\b',n) else 'place'
        types.append(f'Landmark {i+1} is a {kind}.')
    return 'Locate the target in a north-up aerial city map. Left is west, right is east, above is north, below is south.\nInstruction: '+desc+'\nTarget: '+ep['target']+'\n'+' '.join(types)+'\nSummarize the target appearance and its spatial relationship to each numbered landmark.'

def grid_world(scene, size=GRID):
    x0,_,_,y1=scene['bounds']
    cols,rows=np.meshgrid(np.arange(size)+.5,np.arange(size)+.5)
    return np.stack((x0+cols*METRES/size,y1-rows*METRES/size),axis=-1).astype(np.float32)

def spatial_features(ep, scene, size=GRID):
    xy=grid_world(scene,size)
    x0,y0,x1,y1=scene['bounds']
    start=np.asarray(ep['start_pose'][:2]);yaw=ep['start_pose'][3]
    d=xy-start;dist=np.linalg.norm(d,axis=-1)
    angle=(np.arctan2(d[...,1],d[...,0])-yaw+np.pi)%(2*np.pi)-np.pi
    base=[d[...,0]/200,d[...,1]/200,dist/200,np.cos(angle),np.sin(angle),np.abs(angle)/np.pi,
          (xy[...,0]-x0)/410,(x1-xy[...,0])/410,(xy[...,1]-y0)/410,(y1-xy[...,1])/410]
    lms=match_landmarks(ep,scene)
    lmfeatures=[]
    for i in range(MAX_LM):
        if i>=len(lms):
            lmfeatures.append(np.zeros((12,size,size),np.float32));continue
        lm=lms[i]; c=np.array(lm['contour'],np.float32);center=c.mean(0)
        lo=c.min(0);hi=c.max(0);span=np.maximum(hi-lo,5)
        diff=xy-center
        # Signed distance to the complete outline and the containing box.
        pix=np.stack(((c[:,0]-x0)*size/410,(y1-c[:,1])*size/410),-1).round().astype(np.int32)
        mask=cv2.fillPoly(np.zeros((size,size),np.uint8),[pix],1)
        sd=(cv2.distanceTransform(1-mask,cv2.DIST_L2,5)-cv2.distanceTransform(mask,cv2.DIST_L2,5))*410/size
        lmfeatures.append(np.stack([diff[...,0]/100,diff[...,1]/100,np.linalg.norm(diff,axis=-1)/100,
            np.full((size,size),span[0]/100),np.full((size,size),span[1]/100),
            (xy[...,0]-lo[0])/100,(hi[0]-xy[...,0])/100,(xy[...,1]-lo[1])/100,(hi[1]-xy[...,1])/100,
            sd/100,mask.astype(np.float32),np.full((size,size),lm['score'])]).astype(np.float32))
    return np.stack(base).astype(np.float32), np.stack(lmfeatures)

def goal_pixel(ep,scene,size=GRID):
    x0,_,_,y1=scene['bounds']
    return np.array([(ep['goal'][0]-x0)*size/410-.5,(y1-ep['goal'][1])*size/410-.5],np.float32)

def pixel_world(xy,scene,size=GRID):
    x0,_,_,y1=scene['bounds']
    return np.array([x0+(xy[0]+.5)*410/size,y1-(xy[1]+.5)*410/size])
