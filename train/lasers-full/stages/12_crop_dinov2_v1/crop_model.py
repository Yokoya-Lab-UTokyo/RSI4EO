import cv2,numpy as np,torch
from torch import nn
from transformers import AutoModel,AutoConfig
MODEL='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'
FINE_CATEGORIES=['a220','a321','a330','a350','boeing737','boeing747','boeing777','boeing787','arj21','c919','B1-B boomber','dry cargo ship','liquid cargo ship','engineering ship','fishing boat','motorboat','passenger ship','tugboat','warship','small car','cargo truck','dump truck','bus','van','tractor','truck tractor','trailer','excavator']

def object_crop(rgb,box,size=224,expansion=1.4,jitter=None):
 x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2;side=max(12,max(x2-x1,y2-y1)*expansion)
 if jitter is not None:cx+=jitter[0]*side;cy+=jitter[1]*side;side*=jitter[2]
 side=max(8,int(round(side)));left=int(round(cx-side/2));top=int(round(cy-side/2));h,w=rgb.shape[:2]
 crop=rgb[max(0,top):min(h,top+side),max(0,left):min(w,left+side)]
 if crop.size==0:return np.zeros((size,size,3),np.uint8)
 crop=cv2.copyMakeBorder(crop,max(0,-top),max(0,top+side-h),max(0,-left),max(0,left+side-w),cv2.BORDER_REFLECT_101)
 return cv2.resize(crop,(size,size),interpolation=cv2.INTER_LINEAR)

class CropClassifier(nn.Module):
 def __init__(self,pretrained=True,backbone='dinov3'):
  super().__init__();self.backbone=backbone;path=MODEL if backbone=='dinov3' else '/opt/checkpoints/hf/dinov2-large';self.encoder=AutoModel.from_pretrained(path,attn_implementation='sdpa') if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(path),attn_implementation='sdpa')
  if hasattr(self.encoder.embeddings,'mask_token'):self.encoder.embeddings.mask_token.requires_grad_(False)
  self.head=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,len(FINE_CATEGORIES)+1))
  mean,std=([.430,.411,.296],[.213,.156,.143]) if backbone=='dinov3' else ([.485,.456,.406],[.229,.224,.225])
  self.register_buffer('mean',torch.tensor(mean).view(1,3,1,1));self.register_buffer('std',torch.tensor(std).view(1,3,1,1))
 def forward(self,x):
  hidden=self.encoder(pixel_values=(x-self.mean)/self.std).last_hidden_state
  return self.head(torch.cat([hidden[:,0],hidden[:,5 if self.backbone=='dinov3' else 1:].mean(1)],1))
