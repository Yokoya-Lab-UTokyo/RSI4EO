"""Training-only crop synthesis and shared multimodal prompts."""
import json
import math
import re
import numpy as np
import cv2
from PIL import Image
from common import match_landmarks,anonymous_description,pixel_world

VLM_PATH='/opt/checkpoints/hf/Qwen3-VL-4B-Instruct'
CANVAS=160.
SIZE=640

def reflect_sample(image,prompt,answer,horizontal=False,vertical=False):
    """Reflect an automatically labelled sample and its cardinal relationships together."""
    if not horizontal and not vertical:return image,prompt,answer
    data=json.loads(answer)
    def point(p):return [1000-p[0] if horizontal else p[0],1000-p[1] if vertical else p[1]]
    data['point']=point(data['point'])
    if horizontal:image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if vertical:image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    # Explanations of the coordinate convention stay fixed. Reflect only the instruction.
    start=prompt.index('Instruction: ')
    target_start=prompt.index('\nTarget:',start)
    end=prompt.index('\n',target_start+1)
    desc=prompt[start:end]
    pairs=[]
    if horizontal:pairs += [('left','right'),('leftmost','rightmost'),('east','west'),('eastern','western'),('eastmost','westmost')]
    if vertical:pairs += [('above','below'),('top','bottom'),('upper','lower'),('north','south'),('northern','southern'),('northernmost','southernmost'),('topmost','bottommost')]
    mapping={a:b for a,b in pairs}|{b:a for a,b in pairs}
    for north in ['north','south']:
        for east in ['east','west']:
            n=('south' if north=='north' else 'north') if vertical else north
            e=('west' if east=='east' else 'east') if horizontal else east
            mapping[north+east]=n+e
            mapping[north+east+'ern']=n+e+'ern'
    desc=re.sub(r'\b('+ '|'.join(mapping)+r')\b',lambda m:mapping[m[0].lower()],desc,flags=re.I)
    prompt=prompt[:start]+desc+prompt[end:]
    # Every literal numeric pair in the prompt is a normalized map coordinate.
    prompt=re.sub(r'\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]',lambda m:str(point([int(m[1]),int(m[2])])),prompt)
    heading=re.search(r'faces (-?\d+) degrees counterclockwise from east',prompt)
    if heading:
        angle=int(heading[1]);angle=180-angle if horizontal else angle;angle=-angle if vertical else angle
        prompt=prompt[:heading.start(1)]+str((angle+180)%360-180)+prompt[heading.end(1):]
    return image,prompt,json.dumps(data,separators=(',',':'))

def local_prompt(ep,scene,center,side=CANVAS,overlay=False,rich=False):
    lms=match_landmarks(ep,scene)
    desc=anonymous_description(ep,lms,rich=rich)
    def xy(p):return [int(round((p[0]-center[0])/side*1000+500)),int(round((center[1]-p[1])/side*1000+500))]
    lines=[]
    for i,lm in enumerate(lms):
        c=np.array(lm['contour']);c=c[np.linspace(0,len(c)-1,min(8,len(c))).round().astype(int)]
        points=[xy(p) for p in c]
        lines.append(f'Landmark {i+1} outline: {points}.')
    text=('Find the described target in this north-up aerial image. The image covers '+str(int(side))+' metres. '
        'Black areas have not been observed. Use both the image and the landmark map. '
        'Coordinates are [x,y], 0 to 1000 from left to right and top to bottom; coordinates may be outside the image. '
        'Left/west is decreasing x, above/north is decreasing y.\nInstruction: '+desc+'\nTarget: '+ep['target']+'\n'+'\n'.join(lines)+
        '\nReturn only JSON: {"point": [x,y], "visible": true or false}. Estimate the target center even if it is outside observed areas.')
    if overlay:text+='\nThin cyan outlines and yellow numbered labels show the mapped landmarks. They are drawn overlays, not physical objects.'
    if rich:
        bounds=scene['bounds'];text+='\nThe full scene boundary, not the current camera view, is the box '+str([xy([bounds[0],bounds[3]]),xy([bounds[2],bounds[1]])])+'.'
        for i,lm in enumerate(lms):
            if re.search(r'\b(road|street|lane|avenue|drive|passage)\b',lm['name'],re.I):text+=f' Landmark {i+1} is a road.'
    return text

def global_prompt(ep,scene,center,side=410.,overlay=False,rich=False):
    text=local_prompt(ep,scene,center,side,overlay,rich)
    p=ep['start_pose'];pos=[int(round((p[0]-center[0])/side*1000+500)),int(round((center[1]-p[1])/side*1000+500))]
    return text+'\nThe drone starts at '+str(pos)+f' and faces {math.degrees(p[3]):.0f} degrees counterclockwise from east. Predict using the instruction and map.'

def annotate_landmarks(image,ep,scene,center,side=CANVAS):
    image=np.asarray(image).copy();h,w=image.shape[:2]
    for i,lm in enumerate(match_landmarks(ep,scene)):
        c=np.array(lm['contour']);p=np.stack(((c[:,0]-center[0])/side*w+w/2,(center[1]-c[:,1])/side*h+h/2),-1)
        if p[:,0].max()<0 or p[:,1].max()<0 or p[:,0].min()>w or p[:,1].min()>h:continue
        cv2.polylines(image,[p.round().astype(np.int32)],True,(40,220,240),2,cv2.LINE_AA)
        anchor=np.clip(p.mean(0),[12,22],[w-25,h-12]).astype(int)
        cv2.putText(image,str(i+1),tuple(anchor),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(image,str(i+1),tuple(anchor),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,240,30),2,cv2.LINE_AA)
    return Image.fromarray(image)

def sample_crop(ep,scene,rgb,prior,rng,mode='local',overlay=False,rich=False,multiscale=False,image_size=SIZE):
    SIZE=image_size
    x0,y0,x1,y1=scene['bounds'];goal=np.array(ep['goal'][:2]);st=np.array(ep['start_pose'][:2])
    if mode=='global':
        center=np.array([(x0+x1)/2,(y0+y1)/2]);side=410.;mask=np.zeros((SIZE,SIZE),np.uint8)
    else:
        center=np.asarray(prior).copy();side=float(rng.choice([128,160,160,192,224])) if multiscale else CANVAS
        u=rng.random()
        if u<.4:center=goal+rng.normal(0,30,2)
        elif u<.85:center+=rng.normal(0,15,2)
        else:center=goal+rng.normal(0,55,2)
        mask=np.zeros((SIZE,SIZE),np.uint8)
        delta=center-st;dist=np.linalg.norm(delta);unit=delta/max(dist,1)
        heading=np.arctan2(unit[1],unit[0])+rng.normal(0,.15)
        front=np.array([np.cos(heading),np.sin(heading)]);left=np.array([-front[1],front[0]])
        for offset in [0,25,50,75,100]:
            c=center-min(offset,dist)*unit
            corners=c+50*np.array([front+left,front-left,-front-left,-front+left])
            corners=np.stack(((corners[:,0]-center[0])/side*SIZE+SIZE/2,(center[1]-corners[:,1])/side*SIZE+SIZE/2),-1)
            cv2.fillConvexPoly(mask,corners.round().astype(np.int32),1)
        if rng.random()<.1:mask[:]=1
    cx=(center[0]-x0)/.1;cy=(y1-center[1])/.1
    matrix=np.array([[SIZE/(side/.1),0,SIZE/2-cx*SIZE/(side/.1)],[0,SIZE/(side/.1),SIZE/2-cy*SIZE/(side/.1)]],np.float32)
    image=cv2.warpAffine(rgb,matrix,(SIZE,SIZE),flags=cv2.INTER_LINEAR)
    image*=mask[...,None]
    target=[int(round((goal[0]-center[0])/side*1000+500)),int(round((center[1]-goal[1])/side*1000+500))]
    gx=int(np.clip(target[0]*SIZE/1000,0,SIZE-1));gy=int(np.clip(target[1]*SIZE/1000,0,SIZE-1))
    visible=bool(0<=target[0]<1000 and 0<=target[1]<1000 and mask[gy,gx])
    prompt=global_prompt(ep,scene,center,side,overlay,rich) if mode=='global' else local_prompt(ep,scene,center,side,overlay,rich)
    answer=json.dumps({'point':target,'visible':visible},separators=(',',':'))
    image=annotate_landmarks(image,ep,scene,center,side) if overlay else Image.fromarray(image)
    return image,prompt,answer
