"""Predict the probability of a mask meeting each COCO IoU threshold."""
import torch
from torch import nn
from torchvision.models import resnet34

class MaskQuality(nn.Module):
    def __init__(self,arch='r34'):
        super().__init__();self.enc=resnet34(weights=None);self.enc.fc=nn.Linear(512,10)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.arch=arch
        if arch=='dino2_ft':
            from transformers import AutoModel
            self.dino=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov2-large',local_files_only=True,dtype=torch.bfloat16).requires_grad_(False).eval()
            for layer in self.dino.encoder.layer[-6:]:layer.float().requires_grad_(True)
            self.dino_head=nn.Sequential(nn.Linear(2048,256),nn.GELU(),nn.Linear(256,10))
            nn.init.zeros_(self.dino_head[-1].weight);nn.init.zeros_(self.dino_head[-1].bias)
    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'dino'):self.dino.eval()
        return self
    def forward(self,x):
        logits=self.enc((x-self.mean)/self.std)
        if hasattr(self,'dino'):
            from torch.nn import functional as F
            hh=(x.shape[-2]+13)//14;ww=(x.shape[-1]+13)//14
            inp=F.interpolate(x[:,:1].expand(-1,3,-1,-1),(hh*14,ww*14),mode='bilinear',align_corners=False)
            out=self.dino(pixel_values=((inp-self.mean)/self.std).to(torch.bfloat16)).last_hidden_state[:,1:].float()
            out=F.layer_norm(out,(out.shape[-1],));weight=F.interpolate(x[:,2:3],(hh,ww),mode='area').flatten(2).transpose(1,2)
            foreground=(out*weight).sum(1)/weight.sum(1).clamp(min=1)
            logits=logits+self.dino_head(torch.cat([foreground,out.mean(1)],1))
        return logits

def load_quality(path):
    ck=torch.load(path,map_location='cpu',weights_only=False);model=MaskQuality(ck.get('args',{}).get('arch','r34'))
    model.load_state_dict(ck['model'],strict=False);return model.cuda().eval()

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
