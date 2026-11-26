"""Function-preserving channel expansion of a trained nowcasting network."""
import torch
from torch import nn
from torch.nn import functional as F
from nowcast import Nowcaster,Attention,ResBlock
from multiscale_attention import SpatialTransformer


class StochasticResBlock(ResBlock):
    def forward(self,x):
        z=F.silu(self.norm1(self.conv1(x)))
        z=F.dropout2d(z,p=self.dropout_probability,training=self.training)
        z=self.norm2(self.conv2(z))
        return F.silu(self.skip(x)+z*self.se(z))


class WideSpatialTransformer(SpatialTransformer):
    def forward(self,x):
        b,c,h,w=x.shape;z=self.norm1(x)
        if self.pos_gain is not None:
            yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
            freq=torch.exp(torch.linspace(0,3,c//self.position_factor//4,device=x.device))*torch.pi
            pe=torch.cat(((xx[None]*freq[:,None,None]).sin(),(xx[None]*freq[:,None,None]).cos(),(yy[None]*freq[:,None,None]).sin(),(yy[None]*freq[:,None,None]).cos()),0).repeat(self.position_factor,1,1)
            z=z+pe[None].to(z.dtype)*self.pos_gain[None,:,None,None]
        q,k,v=self.qkv(z).reshape(b,3,self.heads,c//self.heads,h*w).unbind(1)
        a=F.scaled_dot_product_attention(q.transpose(-1,-2),k.transpose(-1,-2),v.transpose(-1,-2))
        a=a.transpose(-1,-2).reshape(b,c,h,w)
        x=x+self.proj(a)*self.gamma1[None,:,None,None]
        return x+self.ff(self.norm2(x))*self.gamma2[None,:,None,None]


def expand_modules(module,factor,prefix=''):
    for name,child in list(module.named_children()):
        path=prefix+'.'+name if prefix else name
        if isinstance(child,nn.Conv2d):
            cin=child.in_channels if path=='stem.0' else child.in_channels*factor
            cout=child.out_channels if path in ('head','flowhead') else child.out_channels*factor
            depthwise=child.groups==child.in_channels==child.out_channels
            groups=child.groups*factor if depthwise else child.groups
            if child.groups!=1 and not depthwise:raise ValueError(path)
            replacement=nn.Conv2d(cin,cout,child.kernel_size,child.stride,child.padding,child.dilation,groups,child.bias is not None,child.padding_mode)
            setattr(module,name,replacement)
        elif isinstance(child,nn.GroupNorm):
            setattr(module,name,nn.GroupNorm(child.num_groups*factor,child.num_channels*factor,child.eps,child.affine))
        else:
            expand_modules(child,factor,path)
            if isinstance(child,SpatialTransformer):
                child.__class__=WideSpatialTransformer
                child.position_factor=factor;child.heads*=factor
                for field in ('gamma1','gamma2','pos_gain'):
                    value=getattr(child,field)
                    if value is not None:setattr(child,field,nn.Parameter(value.detach().repeat(factor)))
            elif isinstance(child,Attention):child.heads*=factor


class WideNowcaster(Nowcaster):
    def __init__(self,width=64,factor=2,dropout=0.,**kwargs):
        assert kwargs.get('temporal_channels',0)==0
        super().__init__(width=width,**kwargs)
        self.factor=factor;expand_modules(self,factor)
        self.config.update(architecture='wide',factor=factor)
        if dropout:
            assert 0<dropout<1
            for stack in [*self.enc[2:],*self.up[:2]]:
                for block in stack.modules():
                    if isinstance(block,ResBlock):
                        block.__class__=StochasticResBlock
                        block.dropout_probability=dropout
            self.config['dropout']=dropout


def expanded_state_dict(old,model,noise=0.,noise_mode='gaussian'):
    """Replicate channels, divide incoming dense weights, and preserve packed Q/K/V order."""
    factor=model.factor;result={};ch=[model.config['width']*x for x in [1,2,4,6,8]]
    for key,target in model.state_dict().items():
        value=old[key]
        if value.shape==target.shape:
            result[key]=value.clone();continue
        if value.ndim==1:
            if '.qkv.' in key:
                n=len(value)//3;index=torch.cat([torch.arange(n).repeat(factor)+part*n for part in range(3)])
                value=value[index]
            else:value=value.repeat(target.shape[0]//value.shape[0])
        elif value.ndim==4:
            old_out,old_in=value.shape[:2]
            if '.qkv.' in key:
                n=old_out//3;out_index=torch.cat([torch.arange(n).repeat(factor)+part*n for part in range(3)])
            else:out_index=torch.arange(old_out).repeat(target.shape[0]//old_out)
            expansion=target.shape[1]//old_in
            if key.startswith('up.') and ('.0.conv1.weight' in key or '.0.skip.weight' in key):
                level=3-int(key.split('.')[1]);high=ch[level+1];low=ch[level]
                in_index=torch.cat((torch.arange(high).repeat(expansion),torch.arange(low).repeat(expansion)+high))
            else:in_index=torch.arange(old_in).repeat(expansion)
            value=value[out_index][:,in_index]/expansion
        else:raise ValueError((key,value.shape,target.shape))
        assert value.shape==target.shape,(key,value.shape,target.shape)
        if noise and value.ndim>=2:
            perturbation=torch.randn_like(value)*(value.std()*noise)
            if noise_mode=='balanced':
                # Duplicate input features have identical activations. Redistributing
                # their incoming weights with zero sum preserves the initial function
                # while giving the duplicate channels different backward gradients.
                if expansion>1:
                    average=torch.zeros(value.shape[0],old_in,*value.shape[2:],dtype=value.dtype,device=value.device)
                    average.index_add_(1,in_index,perturbation)
                    perturbation=perturbation-average[:,in_index]/expansion
                    value=value+perturbation
            elif noise_mode=='gaussian':value=value+perturbation
            else:raise ValueError(noise_mode)
        result[key]=value
    return result
