"""A prompted U-Net for detailed ship instance masks."""
from functools import lru_cache
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from torch.nn import functional as F


PATCH_SIZE = 192


class DetailUnet(smp.Unet):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.detail=torch.nn.Sequential(torch.nn.Conv2d(24+kwargs.get('in_channels',4),32,3,padding=1),torch.nn.BatchNorm2d(32),torch.nn.ReLU(inplace=True),
                                         torch.nn.Conv2d(32,32,3,padding=1),torch.nn.BatchNorm2d(32),torch.nn.ReLU(inplace=True),
                                         torch.nn.Conv2d(32,1,1))
        torch.nn.init.zeros_(self.detail[-1].weight);torch.nn.init.zeros_(self.detail[-1].bias)

    def forward(self,x):
        features=self.encoder(x)
        decoded=self.decoder(features)
        logits=self.segmentation_head(decoded)+self.detail(torch.cat([x,decoded],dim=1))
        return logits,self.classification_head(features[-1])


class SatelliteRefiner(torch.nn.Module):
    def __init__(self,base,freeze=12,kind='sat'):
        super().__init__()
        from transformers import AutoModel
        self.base=base
        self.kind=kind
        path='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m' if kind=='sat' else '/opt/checkpoints/hf/dinov2-large'
        self.dino=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa')
        if freeze>=0:
            for p in self.dino.embeddings.parameters():p.requires_grad=False
        layers=self.dino.model.layer if kind=='sat' else self.dino.encoder.layer
        for i,layer in enumerate(layers):
            if i<freeze:
                for p in layer.parameters():p.requires_grad=False
        channels=base.encoder.out_channels[2:]
        self.projections=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(1024,c,1,bias=False),torch.nn.GroupNorm(32,c)) for c in channels])
        self.gates=torch.nn.Parameter(torch.zeros(4))
        self.register_buffer('sat_scale',torch.tensor([.229/.213,.224/.156,.225/.143])[None,:,None,None],persistent=False)
        self.register_buffer('sat_shift',torch.tensor([(.485-.430)/.213,(.456-.411)/.156,(.406-.296)/.143])[None,:,None,None],persistent=False)

    def forward(self,x):
        features=list(self.base.encoder(x))
        h,w=x.shape[-2:]
        if self.kind=='sat':
            states=self.dino(x[:,:3]*self.sat_scale+self.sat_shift,output_hidden_states=True).hidden_states
            ph,pw=h//16,w//16;skip=5;norm=self.dino.norm
        else:
            ph,pw=max(1,round(h/14)),max(1,round(w/14))
            dx=F.interpolate(x[:,:3],size=(ph*14,pw*14),mode='bilinear',align_corners=False)
            states=self.dino(dx,output_hidden_states=True).hidden_states;skip=1;norm=self.dino.layernorm
        for i,projection in enumerate(self.projections):
            z=norm(states[(i+1)*6])[:,skip:].transpose(1,2).reshape(x.shape[0],1024,ph,pw)
            z=F.interpolate(projection(z),size=features[i+2].shape[-2:],mode='bilinear',align_corners=False)
            features[i+2]=features[i+2]+self.gates[i].tanh()*z
        decoded=self.base.decoder(features)
        logits=self.base.segmentation_head(decoded)
        if hasattr(self.base,'detail'):logits=logits+self.base.detail(torch.cat([x,decoded],dim=1))
        return logits,self.base.classification_head(features[-1])


def build_refiner(pretrained=False, encoder='resnet34', detail=False, dino=False, freeze=12,dino_kind='sat',hints=False):
    cls=DetailUnet if detail else smp.Unet
    model = cls(encoder_name=encoder, encoder_weights=None, in_channels=5 if hints else 4,
                     classes=1, decoder_channels=(256,128,64,32,24),
                     aux_params={'pooling': 'avg', 'dropout': 0.2, 'activation': None, 'classes': 1})
    if pretrained:
        file={'resnet34':'resnet34-b627a593.pth','resnet50':'resnet50-11ad3fa6.pth','resnet101':'resnet101-cd907fc2.pth','resnet18':'resnet18-f37072fd.pth'}[encoder]
        state = torch.load('/opt/checkpoints/torch/hub/checkpoints/'+file, map_location='cpu', weights_only=True)
        w = state['conv1.weight']
        state['conv1.weight'] = torch.cat([w, torch.zeros_like(w[:, :1]).repeat(1,2 if hints else 1,1,1)], dim=1)
        model.encoder.load_state_dict(state)
    if dino:model=SatelliteRefiner(model,freeze=freeze,kind=dino_kind)
    return model


def crop_geometry(box, margin=1.65, min_side=24.):
    x1,y1,x2,y2 = np.asarray(box, dtype=np.float32)
    side = max(max(x2-x1, y2-y1)*margin + 4., min_side)
    cx,cy = (x1+x2)/2, (y1+y2)/2
    return np.array([cx-side/2, cy-side/2, cx+side/2, cy+side/2], np.float32)


def crop_patch(gray, box, crop=None, size=PATCH_SIZE):
    box = np.asarray(box, dtype=np.float32)
    crop = crop_geometry(box) if crop is None else crop
    side = float(crop[2]-crop[0])
    scale = size / side
    matrix = np.array([[scale,0,(.5-crop[0])*scale-.5],
                       [0,scale,(.5-crop[1])*scale-.5]], dtype=np.float32)
    im = cv2.warpAffine(gray, matrix, (size,size), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    xs = crop[0] + (np.arange(size,dtype=np.float32)+.5)*side/size
    ys = crop[1] + (np.arange(size,dtype=np.float32)+.5)*side/size
    cx,cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    sx,sy = max((box[2]-box[0])*.55,2.), max((box[3]-box[1])*.55,2.)
    prompt = np.exp(-.5*(((xs[None,:]-cx)/sx)**2+((ys[:,None]-cy)/sy)**2))
    return im, prompt.astype(np.float32), matrix, crop


def make_input(im, prompt):
    x = np.repeat(im[None],3,axis=0).astype(np.float32)/255.
    x = (x-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None]
    return np.concatenate([x,np.asarray(prompt,dtype=np.float32)[None]],axis=0)


def make_mask_hint(items,crop,size,shift=.5):
    result=np.zeros((size,size),np.float32);denom=0.;scale=size/float(crop[2]-crop[0])
    for score,box,mask,weight,*_ in items:
        sx=(box[2]-box[0])/mask.shape[1];sy=(box[3]-box[1])/mask.shape[0]
        mat=np.array([[sx*scale,0,(box[0]+shift+.5*sx-crop[0])*scale-.5],
                      [0,sy*scale,(box[1]+shift+.5*sy-crop[1])*scale-.5]],np.float32)
        value=float(score*weight);denom+=value
        result+=cv2.warpAffine(mask.astype(np.float32),mat,(size,size),flags=cv2.INTER_LINEAR,borderValue=0)*value
    return result/max(denom,1e-8)


def paste_patch(prob, crop, shape):
    h,w = shape
    side = crop[2]-crop[0]
    s = side/prob.shape[-1]
    matrix = np.array([[s,0,crop[0]+.5*s-.5],[0,s,crop[1]+.5*s-.5]],np.float32)
    return cv2.warpAffine(prob.astype(np.float32), matrix, (w,h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
