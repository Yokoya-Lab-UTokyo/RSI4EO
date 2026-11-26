"""Predict the probability of a mask meeting each COCO IoU threshold."""
import torch
from torch import nn
from torchvision.models import resnet34

class MaskQuality(nn.Module):
    def __init__(self):
        super().__init__();self.enc=resnet34(weights=None);self.enc.fc=nn.Linear(512,10)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):return self.enc((x-self.mean)/self.std)

@torch.inference_mode()
def score_masks(model,image,instances,tta=4):
    import cv2,numpy as np
    from pycocotools import mask as mu
    from predict_seg import transform
    gray=image[:,:,0].astype(np.float32)/255;inputs=[]
    for inst in instances:
        mask=mu.decode(inst['rle']);x,y,w,h=mu.toBbox(inst['rle']);cx=x+w/2;cy=y+h/2;scale=192/max(16,max(w,h)*2.1)
        mat=np.array([[scale,0,96-scale*cx],[0,scale,96-scale*cy]],np.float32)
        crop=cv2.warpAffine(gray,mat,(192,192),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        prompt=cv2.warpAffine(mask.astype(np.float32),mat,(192,192),flags=cv2.INTER_LINEAR)
        inputs.append(np.stack([crop,crop,prompt]))
    scores=[]
    for start in range(0,len(inputs),48):
        x=torch.from_numpy(np.stack(inputs[start:start+48])).cuda();result=[]
        for k in range(tta):
            with torch.autocast('cuda',dtype=torch.bfloat16):result.append(model(transform(x,k)).float().sigmoid().mean(1))
        scores.extend(torch.stack(result).mean(0).cpu().numpy().tolist())
    return scores
