"""Frozen test-time symmetry averaging; no adaptation or cross-sample state."""
import torch

class CompiledForecast(torch.nn.Module):
    """Compile fixed-batch inference, padding only with independent zero inputs."""
    def __init__(self, model, batch):
        super().__init__()
        self.motion = model.motion
        self.batch = batch
        self.model = torch.compile(model, dynamic=False)

    def forward(self, x, flow):
        count = len(x)
        if count < self.batch:
            x = torch.cat((x, x.new_zeros(self.batch-count, *x.shape[1:])))
            x = x.contiguous(memory_format=torch.channels_last)
            flow = torch.cat((flow, flow.new_zeros(self.batch-count, *flow.shape[1:])))
        result = self.model(x, flow)
        return tuple(value[:count] if value is not None else None for value in result)


def transform(x, flow, k, flip):
    x=torch.rot90(x,k,(-2,-1))
    flow=torch.rot90(flow,k,(-2,-1))
    u,v=flow[:,0],flow[:,1]
    if k==1:flow=torch.stack((v,-u),1)
    elif k==2:flow=-flow
    elif k==3:flow=torch.stack((-v,u),1)
    if flip:
        x=x.flip(-1);flow=flow.flip(-1)*flow.new_tensor([-1,1])[None,:,None,None]
    return x.contiguous(memory_format=torch.channels_last),flow.contiguous()

def invert(p,k,flip):
    if flip:p=p.flip(-1)
    return torch.rot90(p,-k,(-2,-1))

def predict_probabilities(models,x,flow,views=None,calibrations=None,scales=None,aggregation='mean',precision='bfloat16',calibration_order='view'):
    assert precision in ('bfloat16','float16','float32')
    assert calibration_order in ('view','average')
    if calibration_order=='average':
        assert aggregation=='mean'
        total=None;den=0.
        for index,(model,weight) in enumerate(models):
            scale=scales[index] if scales else 1
            p=predict_probabilities([(model,1.)],x,flow,views,None,[scale],'mean',precision)
            cal=calibrations[index] if calibrations else None
            if cal is not None:
                assert 'slope' in cal
                slope=torch.as_tensor(cal['slope'],device=p.device,dtype=p.dtype)[None,:,:,None,None]
                intercept=torch.as_tensor(cal['intercept'],device=p.device,dtype=p.dtype)[None,:,:,None,None]
                p=(torch.logit(p.clamp(.001,.999))*slope+intercept).sigmoid()
            weight=torch.as_tensor(weight,device=x.device,dtype=torch.float32)
            if weight.ndim==1:weight=weight[None,None,:,None,None]
            elif weight.ndim==2:weight=weight[None,:,:,None,None]
            total=p*weight if total is None else total+p*weight
            den=den+weight
        return total/den
    views=views or [[0,False]]
    total=None;den=0.
    for view in views:
        k,flip=view[:2]
        dy,dx=view[2:] if len(view)>2 else (0,0)
        xx,ff=transform(x,flow,k,flip) if k or flip else (x,flow)
        if dy or dx:xx,ff=shift_view(xx,ff,dy,dx)
        for index,(model,weight) in enumerate(models):
            model_x,model_flow=xx,ff
            scale=scales[index] if scales else 1
            if scale!=1:
                from torch.nn import functional as F
                size=int(round(xx.shape[-1]*scale/32))*32
                model_x=F.interpolate(xx,size=(size,size),mode='bilinear',align_corners=False)
                model_flow=F.interpolate(ff,size=(size//2,size//2),mode='bilinear',align_corners=False)*(size/xx.shape[-1])
            with torch.autocast('cuda',dtype=getattr(torch,precision),enabled=precision!='float32'):
                logits,_,_=model(model_x,model_flow)
            p=logits.float().sigmoid()
            if scale!=1:
                b,t,c,h,w=p.shape
                p=F.interpolate(p.reshape(b,t*c,h,w),size=xx.shape[-2:],mode='bilinear',align_corners=False).reshape(b,t,c,*xx.shape[-2:])
            if dy or dx:p=unshift_prediction(p,dy,dx)
            p=invert(p,k,flip)
            if calibrations and calibrations[index] is not None:
                cal=calibrations[index]
                if 'slope' in cal:
                    slope=torch.as_tensor(cal['slope'],device=p.device,dtype=p.dtype)[None,:,:,None,None]
                    intercept=torch.as_tensor(cal['intercept'],device=p.device,dtype=p.dtype)[None,:,:,None,None]
                    p=(torch.logit(p.clamp(.001,.999))*slope+intercept).sigmoid()
                else:
                    center=torch.as_tensor(cal['center'],device=p.device,dtype=p.dtype)
                    if center.ndim==1:center=center[None,None,:,None,None]
                    else:center=center[None,:,:,None,None]
                    temperature=cal.get('temperature',1.0)
                    p=((torch.logit(p.clamp(.0001,.9999))-torch.logit(center.clamp(.0001,.9999)))/temperature).sigmoid()
            if aggregation=='logit':p=torch.logit(p.clamp(1e-6,1-1e-6))
            elif aggregation!='mean':
                assert isinstance(aggregation,(int,float)) and aggregation>0
                p=p.clamp_min(1e-6).pow(aggregation)
            weight=torch.as_tensor(weight,device=x.device,dtype=torch.float32)
            if weight.ndim==1:weight=weight[None,None,:,None,None]
            elif weight.ndim==2:weight=weight[None,:,:,None,None]
            total=p*weight if total is None else total+p*weight
            den=den+weight
    result=total/den
    if aggregation=='logit':return result.sigmoid()
    if aggregation!='mean':return result.clamp_min(0).pow(1/aggregation)
    return result


def smooth_probabilities(p,sigma):
    """Optional fixed spatial smoothing, independently within each sample and lead."""
    if not sigma:return p
    from torch.nn import functional as F
    b,t,c,h,w=p.shape
    sig=torch.as_tensor(sigma,device=p.device,dtype=p.dtype)
    if sig.ndim==0:sig=sig.expand(c)
    if sig.ndim==1:sig=sig[None].expand(t,-1)
    radius=max(1,int(float(sig.max())*3+.5))
    xx=torch.arange(-radius,radius+1,device=p.device,dtype=p.dtype)
    kernel=torch.exp(-xx[None,None,:].square()/(2*sig[:,:,None].clamp_min(.01).square()))
    kernel=kernel/kernel.sum(-1,keepdim=True)
    k=(kernel[:,:,:,None]*kernel[:,:,None,:]).reshape(t*c,1,2*radius+1,2*radius+1)
    z=F.conv2d(F.pad(p.reshape(b,t*c,h,w),(radius,radius,radius,radius),mode='reflect'),k,groups=t*c)
    return z.reshape(b,t,c,h,w)


def shift_view(x,flow,dy,dx):
    from torch.nn import functional as F
    b,_,h,w=x.shape
    # Positive offsets insert a zero margin and move the observed sequence right/down.
    x=F.pad(x,(dx,0,dy,0))[:,:,:h,:w]
    fh,fw=flow.shape[-2:]
    yy,xx=torch.meshgrid(torch.linspace(-1,1,fh,device=x.device),torch.linspace(-1,1,fw,device=x.device),indexing='ij')
    grid=torch.stack((xx-dx/(fw-1),yy-dy/(fh-1)),-1)[None].expand(b,-1,-1,-1)
    flow=F.grid_sample(flow,grid,padding_mode='border',align_corners=True)
    return x.contiguous(memory_format=torch.channels_last),flow


def unshift_prediction(p,dy,dx):
    from torch.nn import functional as F
    b,t,c,h,w=p.shape
    q=p[...,dy:,dx:].reshape(b,t*c,h-dy,w-dx)
    q=F.pad(q,(0,dx,0,dy),mode='replicate')
    return q.reshape(b,t,c,h,w)
