import numpy as np,cv2,torch
from torch import nn
from torch.nn import functional as F
from seg_model import Conv,Residual

def box_map(boxes,size,jitter=0.0,drop=False):
 # boxes are in the 0..1000 coordinate system.
 a=np.zeros((size,size),np.float32)
 if drop or not boxes:return np.stack([np.ones_like(a),np.zeros_like(a)])
 yy,xx=np.mgrid[:size,:size];dist=np.full((size,size),-1,np.float32)
 for b in boxes:
  b=np.array(b,np.float32)*size/1000
  if jitter:
   d=np.array([max(2,b[2]-b[0]),max(2,b[3]-b[1])]*2)*jitter;b+=np.random.uniform(-1,1,4)*d
  x1,x2=sorted([b[0],b[2]]);y1,y2=sorted([b[1],b[3]])
  a[max(0,int(y1)):min(size,int(y2)+1),max(0,int(x1)):min(size,int(x2)+1)]=1
  dx=np.maximum(x1-xx,xx-x2)/max(x2-x1,3);dy=np.maximum(y1-yy,yy-y2)/max(y2-y1,3)
  signed=np.clip(-np.maximum(dx,dy),-1,1);dist=np.maximum(dist,signed)
 return np.stack([a,dist]).astype(np.float32)
class PromptRefiner(nn.Module):
 def __init__(self):
  super().__init__();self.category=nn.Embedding(122,32)
  self.trunk=nn.Sequential(Conv(128+32+1+2,64),Residual(64),Residual(64))
  self.fine=nn.Sequential(Conv(64+64+1+2,64),Residual(64),nn.Conv2d(64,1,1))
  nn.init.zeros_(self.fine[-1].weight);nn.init.zeros_(self.fine[-1].bias)
 def forward(self,logits,features,stem,ci,regions,bi=None):
  if bi is None:bi=torch.zeros(len(ci),dtype=torch.long,device=ci.device)
  logit=logits[bi,ci][:,None];feat=features[bi];st=stem[bi];cat=self.category(ci)[:,:,None,None].expand(-1,-1,*feat.shape[-2:])
  reg=F.interpolate(regions,size=feat.shape[-2:],mode='bilinear',align_corners=False)
  base=F.interpolate(logit,size=feat.shape[-2:],mode='bilinear',align_corners=False)
  y=self.trunk(torch.cat([feat,cat,base,reg],1))
  y=F.interpolate(y,size=st.shape[-2:],mode='bilinear',align_corners=False);base=F.interpolate(logit,size=st.shape[-2:],mode='bilinear',align_corners=False);reg=F.interpolate(regions,size=st.shape[-2:],mode='bilinear',align_corners=False)
  return base+self.fine(torch.cat([y,st,base,reg],1))
