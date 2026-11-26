"""A prompted U-Net for detailed ship instance masks."""
from functools import lru_cache
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp


PATCH_SIZE = 192


def build_refiner(pretrained=False):
    model = smp.Unet(encoder_name='resnet34', encoder_weights=None, in_channels=4,
                     classes=1, decoder_channels=(256,128,64,32,24),
                     aux_params={'pooling': 'avg', 'dropout': 0.2, 'activation': None, 'classes': 1})
    if pretrained:
        state = torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth', map_location='cpu', weights_only=True)
        w = state['conv1.weight']
        state['conv1.weight'] = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
        model.encoder.load_state_dict(state)
    return model


def crop_geometry(box, margin=1.65):
    x1,y1,x2,y2 = np.asarray(box, dtype=np.float32)
    side = max(max(x2-x1, y2-y1)*margin + 4., 24.)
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
    return np.concatenate([x,prompt[None]],axis=0)


def paste_patch(prob, crop, shape):
    h,w = shape
    side = crop[2]-crop[0]
    s = side/prob.shape[-1]
    matrix = np.array([[s,0,crop[0]+.5*s-.5],[0,s,crop[1]+.5*s-.5]],np.float32)
    return cv2.warpAffine(prob.astype(np.float32), matrix, (w,h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
