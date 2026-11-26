"""Recognize shared pixels between chips, using only the current input images."""
from collections import defaultdict,deque
import hashlib
import cv2
import numpy as np

def detect_links(paths):
    cv2.setNumThreads(0)
    hashes={side:[] for side in ['left','right','top','bottom']};duplicates=defaultdict(list)
    for path in paths:
        im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape!=(800,800):
            for values in hashes.values():values.append(None)
            continue
        strips={'left':im[:,:200].T,'right':im[:,600:].T,'top':im[:200,:],'bottom':im[600:,:]}
        if im.std()>1.5:duplicates[hashlib.sha256(im.tobytes()).digest()].append(len(hashes['left']))
        for side,strip in strips.items():
            texture=strip.astype(np.float32)
            texture-=cv2.GaussianBlur(texture,(5,5),0)
            valid=strip.std()>1.5 and texture.std()>.4
            hashes[side].append(hashlib.sha256(strip.tobytes()).digest() if valid else None)
    links=[]
    for indices in duplicates.values():
        for i in indices[1:]:links.append((i,indices[0],0,0))
    for side,opposite,dy,dx in [('left','right',0,-600),('top','bottom',-600,0)]:
        lookup=defaultdict(list)
        for j,key in enumerate(hashes[opposite]):
            if key is not None:lookup[key].append(j)
        for i,key in enumerate(hashes[side]):
            if key is None:continue
            for j in lookup[key]:
                if j!=i:links.append((i,j,dy,dx))
    return links

def infer_geometry(paths,known):
    if len(paths)<2:return {}
    links=detect_links(paths);graph=defaultdict(list)
    for i,j,dy,dx in links:graph[i].append((j,dy,dx));graph[j].append((i,-dy,-dx))
    seen=set();result={};component=0
    for first in graph:
        if first in seen:continue
        pos={first:(0,0)};queue=deque([first]);consistent=True
        while queue:
            i=queue.popleft();seen.add(i);y,x=pos[i]
            for j,dy,dx in graph[i]:
                expected=(y+dy,x+dx)
                if j in pos:
                    if pos[j]!=expected:consistent=False
                else:pos[j]=expected;queue.append(j)
        anchors=[(i,known[paths[i].stem]) for i in pos if known.get(paths[i].stem) is not None]
        if anchors:
            i,(scene,y,x,_,_)=anchors[0];oy=y-pos[i][0];ox=x-pos[i][1]
            if any(sc!=scene or yy-pos[j][0]!=oy or xx-pos[j][1]!=ox for j,(sc,yy,xx,_,_) in anchors):consistent=False
        else:scene='visual_'+str(component);oy=ox=0
        component+=1
        if not consistent:continue
        for i,(y,x) in pos.items():result[paths[i].stem]=(scene,y+oy,x+ox,800,800)
    return result
