"""Native-resolution neural inference with optional spatial ensembling."""
import math
import torch
import torch.nn.functional as F


def direct(model,x):
    with torch.autocast('cuda',dtype=getattr(model,'inference_dtype',torch.bfloat16)):
        return model(x).float()


def tiled(model,x,window):
    h,w=x.shape[-2:]
    if window>=min(h,w):
        return direct(model,x)
    ys=[round(i*(h-window)/max(1,math.ceil(h/window)-1)) for i in range(math.ceil(h/window))]
    xs=[round(i*(w-window)/max(1,math.ceil(w/window)-1)) for i in range(math.ceil(w/window))]
    weight=torch.hann_window(window,periodic=False,device=x.device).clamp_min(.05)
    weight=weight[:,None]*weight[None,:]
    total=torch.zeros((len(x),h,w),device=x.device)
    count=torch.zeros((h,w),device=x.device)
    for y in ys:
        for z in xs:
            p=direct(model,x[:,:,y:y+window,z:z+window])
            total[:,y:y+window,z:z+window]+=p*weight
            count[y:y+window,z:z+window]+=weight
    return total/count.clamp_min(1e-8)


def predict_view(model,x,view):
    old_dtype=getattr(model,'inference_dtype',torch.bfloat16)
    model.inference_dtype=torch.float16 if view.get('precision')=='fp16' else torch.bfloat16
    h,w=x.shape[-2:]
    pad=int(view.get('pad',0))
    inp=x
    if pad:
        multiple=int(view.get('multiple',32))
        inp=F.pad(inp,(pad,pad+(-w-2*pad)%multiple,pad,pad+(-h-2*pad)%multiple),mode='reflect')
    padded_shape=inp.shape[-2:]
    resize=view.get('resize')
    if resize:
        inp=F.interpolate(inp,(int(resize),int(resize)),mode='bilinear',align_corners=False)
    rope=view.get('rope',1.)
    encoder=getattr(model,'encoder',None)
    if hasattr(encoder,'rope_scale'):
        old_rope=encoder.rope_scale
        encoder.rope_scale=rope
    tta=int(view.get('tta',1))
    if tta not in (1,2,4,8):
        raise ValueError('TTA count must be 1, 2, 4 or 8')
    aggregation=view.get('aggregation','mean')
    if aggregation not in ('mean','median','trimmed'):
        raise ValueError('Unknown spatial aggregation: '+aggregation)
    individual=[]
    total=None
    for aug in range(tta):
        a=inp.transpose(-2,-1) if aug>=4 else inp
        flip=aug%4
        dims=([-1] if flip==1 else [-2] if flip==2 else [-2,-1] if flip==3 else [])
        if dims:
            a=a.flip(dims)
        p=tiled(model,a,int(view['window'])) if view.get('window') else direct(model,a)
        if dims:
            p=p.flip(dims)
        if aug>=4:
            p=p.transpose(-2,-1)
        if aggregation!='mean':
            individual.append(p)
        total=p if total is None else total+p
    if hasattr(encoder,'rope_scale'):
        encoder.rope_scale=old_rope
    model.inference_dtype=old_dtype
    total=total/tta
    if aggregation!='mean':
        ordered=torch.stack(individual).sort(dim=0).values
        if aggregation=='median':
            total=(ordered[(tta-1)//2]+ordered[tta//2])/2
        elif tta>2:
            total=ordered[1:-1].mean(0)
    if resize:
        total=F.interpolate(total[:,None],padded_shape,mode='bilinear',align_corners=False)[:,0]
    return total[:,pad:pad+h,pad:pad+w]
