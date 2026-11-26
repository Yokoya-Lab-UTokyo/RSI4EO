"""Image- and DINO-guided neural fusion/refinement of calibrated stereo predictions."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from stereo import conv2,Res2

class PixelNorm(nn.Module):
    def __init__(self,channels):
        super().__init__();self.weight=nn.Parameter(torch.ones(channels));self.bias=nn.Parameter(torch.zeros(channels))
    def forward(self,x):
        y=F.layer_norm(x.permute(0,2,3,1).float(),(x.shape[1],),self.weight,self.bias,1e-5)
        return y.to(x.dtype).permute(0,3,1,2).contiguous()

def replace_norm(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm2d):setattr(module,name,PixelNorm(child.num_features))
        else:replace_norm(child)

def adapt_input_weight(weight,old_teachers,new_teachers,old_confidence=False,new_confidence=False,old_matching=False,new_matching=False,old_sgm=False,new_sgm=False):
    channels=new_teachers+5+(new_teachers if new_confidence else 0)+(9 if new_matching else 0)+(2 if new_sgm else 0)
    result=weight.new_zeros(weight.shape[0],channels,*weight.shape[2:]);shared=min(old_teachers,new_teachers)
    result[:,:4]=weight[:,:4];result[:,4:4+shared]=weight[:,4:4+shared]
    result[:,4+new_teachers]=weight[:,4+old_teachers]
    if old_confidence and new_confidence:
        result[:,5+new_teachers:5+new_teachers+shared]=weight[:,5+old_teachers:5+old_teachers+shared]
    if old_matching and new_matching:result[:,-9:]=weight[:,-9:]
    if old_sgm and new_sgm:
        a=5+old_teachers+(old_teachers if old_confidence else 0);b=5+new_teachers+(new_teachers if new_confidence else 0)
        result[:,b:b+2]=weight[:,a:a+2]
    return result

class FusionRefiner(nn.Module):
    def __init__(self,teachers=2,norm='batch',width=1,input_extras=0,semantic_channels=2048):
        super().__init__();self.config={'teachers':teachers,'norm':norm}
        if width!=1:self.config['width']=width
        if semantic_channels!=2048:self.config['semantic_channels']=semantic_channels
        a,b,c,d,e=[x*width for x in (24,32,64,96,128)]
        self.enc0=nn.Sequential(conv2(teachers+5+input_extras,a),Res2(a))
        self.enc1=nn.Sequential(conv2(a,b,s=2),Res2(b))
        self.enc2=nn.Sequential(conv2(b,c,s=2),Res2(c))
        self.enc3=nn.Sequential(conv2(c,d,s=2),Res2(d))
        self.enc4=nn.Sequential(conv2(d,e,s=2),Res2(e))
        self.dino=nn.Sequential(conv2(semantic_channels,c,1),Res2(c))
        self.fuse=nn.Sequential(conv2(e+c,e),Res2(e))
        self.dec3=nn.Sequential(conv2(e+d,d),Res2(d))
        self.dec2=nn.Sequential(conv2(d+c,c),Res2(c))
        self.dec1=nn.Sequential(conv2(c+b,b),Res2(b))
        self.dec0=nn.Sequential(conv2(b+a,a),Res2(a))
        self.out=nn.Conv2d(a,teachers+1,3,padding=1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        if norm=='pixel':replace_norm(self)
    def forward(self,left,warped,physical,preds,dino):
        x=torch.cat([left,warped,left-warped,physical/64,preds/64,preds.std(1,keepdim=True,unbiased=False)/8],1)
        a=self.enc0(x);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c);e=self.enc4(d)
        di=self.dino(dino)
        if di.shape[-2:]!=e.shape[-2:]:di=F.interpolate(di,size=e.shape[-2:],mode='bilinear',align_corners=False)
        e=self.fuse(torch.cat([e,di],1))
        for skip,layer in [(d,self.dec3),(c,self.dec2),(b,self.dec1),(a,self.dec0)]:
            e=layer(torch.cat([F.interpolate(e,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        out=self.out(e).float();weights=out[:,:-1].softmax(1);delta=8*torch.tanh(out[:,-1:])
        return (weights*preds.float()).sum(1,keepdim=True)+delta
