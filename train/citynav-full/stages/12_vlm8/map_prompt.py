"""Render only public landmark geometry for a global location prior."""
import json
import numpy as np
import cv2
from PIL import Image
from common import match_landmarks,anonymous_description

def map_input(ep,scene,size=640):
    x0,y0,x1,y1=scene['bounds'];side=410.
    def pixels(c):
        c=np.asarray(c);return np.stack(((c[...,0]-x0)/side*size,(y1-c[...,1])/side*size),-1).round().astype(np.int32)
    image=np.full((size,size,3),245,np.uint8)
    for lm in scene['landmarks']:
        c=pixels(lm['contour']);cv2.polylines(image,[c],True,(190,190,190),1,cv2.LINE_AA)
    lm=match_landmarks(ep,scene)
    colors=[(40,120,220),(220,70,50),(70,165,60),(170,60,180)]
    for i,l in enumerate(lm):
        c=pixels(l['contour']);shade=image.copy();cv2.fillPoly(shade,[c],colors[i]);image=cv2.addWeighted(image,.8,shade,.2,0)
        cv2.polylines(image,[c],True,colors[i],2,cv2.LINE_AA)
        anchor=np.clip(c.mean(0),[5,25],[size-25,size-5]).astype(int)
        cv2.putText(image,str(i+1),tuple(anchor),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),5,cv2.LINE_AA)
        cv2.putText(image,str(i+1),tuple(anchor),cv2.FONT_HERSHEY_SIMPLEX,.9,colors[i],2,cv2.LINE_AA)
    start=ep['start_pose'];p=pixels(np.array(start[:2]));q=pixels(np.array(start[:2])+15*np.array([np.cos(start[3]),np.sin(start[3])]))
    cv2.arrowedLine(image,tuple(p),tuple(q),(0,0,0),3,cv2.LINE_AA,tipLength=.3);cv2.circle(image,tuple(p),4,(0,0,0),-1)
    c=pixels(np.array([[x0,y0],[x1,y1]]));cv2.rectangle(image,tuple(c[0]),tuple(c[1]),(80,80,80),2)
    desc=anonymous_description(ep,lm,rich=True)
    prompt=('Predict where the described target is in this north-up city map. The map covers 410 metres. '
        'It shows public landmark outlines, not an aerial photograph. Colored outlines are numbered reference landmarks; pale gray outlines show other named places. '
        'The black arrow shows the starting position and heading of the drone. The target usually lies in the direction the drone faces. '
        'Coordinates [x,y] are 0 to 1000 from left to right and from top to bottom. North is up, east is right.\n'
        'Instruction: '+desc+'\nTarget: '+ep['target']+'\n')
    for i,l in enumerate(lm):
        c=np.array(l['contour']);center=c.mean(0);extent=c.max(0)-c.min(0)
        prompt+=f'Landmark {i+1}: center [{(center[0]-x0)/410*1000:.0f},{(y1-center[1])/410*1000:.0f}], width {extent[0]:.0f} m, height {extent[1]:.0f} m.\n'
    prompt+='Return only JSON: {"point": [x,y], "visible": false}. Give your best estimate from the instruction, landmarks and starting direction.'
    return Image.fromarray(image),prompt

def map_target(ep,scene):
    x0,_,_,y1=scene['bounds'];g=ep['goal']
    return json.dumps(dict(point=[round((g[0]-x0)/410*1000),round((y1-g[1])/410*1000)],visible=False),separators=(',',':'))
