"""Spatial U-Net models with explicit seasonal or learned temporal aggregation."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def add_indices(x):
    from temporal_data import MEAN,STD
    raw=(x*torch.as_tensor(STD,device=x.device)[None,None,:,None,None]+torch.as_tensor(MEAN,device=x.device)[None,None,:,None,None]).clamp_min(0)
    nir=raw[:,:,6];red=raw[:,:,2];green=raw[:,:,1];re=raw[:,:,4];swir=raw[:,:,8]
    idx=torch.stack([(nir-red)/(nir+red+400),(nir-green)/(nir+green+400),(nir-swir)/(nir+swir+400),(nir-re)/(nir+re+400)],2)*2
    return torch.cat([x,idx],2)

def norm(c):return nn.GroupNorm(min(8,c),c)
class ConvBlock(nn.Module):
    def __init__(self,ci,co,stride=1):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(ci,co,3,stride,padding=1,bias=False),norm(co),nn.SiLU(inplace=True),nn.Conv2d(co,co,3,padding=1,bias=False),norm(co))
        self.skip=nn.Conv2d(ci,co,1,stride,bias=False) if ci!=co or stride!=1 else nn.Identity()
    def forward(self,x):return F.silu(self.conv(x)+self.skip(x),inplace=True)
class UpBlock(nn.Module):
    def __init__(self,ci,skip,co):
        super().__init__();self.block=ConvBlock(ci+skip,co)
    def forward(self,x,s):return self.block(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
class TemporalPool(nn.Module):
    def __init__(self,c,heads=8,key_dim=16,depth=0,adaptive=False,season_norm=False,joint_depth=0):
        super().__init__();self.c=c;self.heads=heads;self.key_dim=key_dim
        self.pre=nn.LayerNorm(c)
        self.season_norm=season_norm
        self.keys=nn.Linear(c,heads*key_dim)
        self.query=nn.Parameter(torch.randn(heads,key_dim)*.1)
        self.query_context=nn.Linear(c,heads*key_dim) if adaptive else None
        if self.query_context is not None:
            nn.init.zeros_(self.query_context.weight);nn.init.zeros_(self.query_context.bias)
        self.values=nn.Linear(c,c)
        self.tile=nn.Embedding(4,c)
        self.date_mlp=nn.Sequential(nn.Linear(33,c),nn.SiLU(),nn.Linear(c,c))
        self.joint=nn.ModuleList([nn.Sequential(nn.LayerNorm(c),nn.Linear(c,c*2),nn.GELU(),nn.Linear(c*2,c)) for _ in range(joint_depth)])
        self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(c,8,c*2,dropout=.1,activation='gelu',batch_first=True,norm_first=True),depth,enable_nested_tensor=False) if depth else None
        self.out=nn.Sequential(nn.Conv2d(c,c,1),norm(c),nn.SiLU(),nn.Dropout2d(.1),nn.Conv2d(c,c,1))
    def forward(self,x,dates,tile):
        b,t,c,h,w=x.shape
        freq=2*math.pi*torch.arange(1,17,device=x.device)[None,None]/430
        phase=dates[:,:,None]*freq
        pos=torch.cat([torch.sin(phase),torch.cos(phase),dates[:,:,None]/200-1],-1)
        pos=self.date_mlp(pos)+self.tile(tile)[:,None]*.1
        z=x.permute(0,3,4,1,2).contiguous()
        if self.season_norm:
            v=(dates>=-100).to(z.dtype)[:,None,None,:,None,None]
            zz=z.reshape(b,h,w,t,self.heads,c//self.heads)
            denom=v.sum(3,keepdim=True)*(c//self.heads)
            mean=(zz*v).sum((3,5),keepdim=True)/denom.clamp_min(1)
            var=((zz-mean).square()*v).sum((3,5),keepdim=True)/denom.clamp_min(1)
            z=((zz-mean)*torch.rsqrt(var+1e-5)).reshape(b,h,w,t,c)*self.pre.weight+self.pre.bias
        else:z=self.pre(z)
        z=z+pos[:,None,None]
        for block in self.joint:z=z+block(z)
        if self.temporal is not None:
            mask=(dates<-100)[:,None,None].expand(-1,h,w,-1).reshape(b*h*w,t)
            z=self.temporal(z.reshape(b*h*w,t,c),src_key_padding_mask=mask).reshape(b,h,w,t,c)
        keys=self.keys(z).view(b,h,w,t,self.heads,self.key_dim)
        query=self.query
        if self.query_context is not None:
            valid=(dates>=-100).float()[:,None,None,:,None]
            context=(z*valid).sum(3)/valid.sum(3).clamp_min(1)
            query=self.query_context(context).reshape(b,h,w,1,self.heads,self.key_dim)+query
        att=(keys*query).sum(-1)/math.sqrt(self.key_dim)
        att=att.permute(0,4,3,1,2).masked_fill((dates<-100)[:,None,:,None,None],-1e4).softmax(2) # B heads T H W
        val=self.values(z).view(b,h,w,t,self.heads,c//self.heads).permute(0,4,5,3,1,2)
        out=(val*att[:, :,None]).sum(3).reshape(b,c,h,w)
        return self.out(out),att
class UTAE(nn.Module):
    def __init__(self,width=32,heads=8,depth=0,spatial_depth=0,indices=False,joint_depth=0,**kw):
        super().__init__();cs=[width,width*2,width*4,width*8];self.heads=heads
        self.indices=indices
        self.enc=nn.ModuleList([ConvBlock(14 if indices else 10,cs[0])]+[ConvBlock(cs[i-1],cs[i],2) for i in range(1,4)])
        self.pool=TemporalPool(cs[-1],heads,depth=depth,joint_depth=joint_depth)
        self.spatial=nn.TransformerEncoder(nn.TransformerEncoderLayer(cs[-1],8,cs[-1]*2,dropout=.1,activation='gelu',batch_first=True,norm_first=True),spatial_depth,enable_nested_tensor=False) if spatial_depth else None
        self.up=nn.ModuleList([UpBlock(cs[3],cs[2],cs[2]),UpBlock(cs[2],cs[1],cs[1]),UpBlock(cs[1],cs[0],cs[0])])
        self.head=nn.Sequential(nn.Conv2d(cs[0],cs[0],3,padding=1),nn.SiLU(),nn.Conv2d(cs[0],19,1))
        self.aux=nn.Conv2d(cs[2],19,1)
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t=x.shape[:2];z=x.flatten(0,1);fs=[]
        projections=getattr(self,'feature_project',None)
        for index,block in enumerate(self.enc):
            z=block(z)
            feature=projections[index](z) if projections is not None else z
            fs.append(feature.unflatten(0,(b,t)))
        z,att=self.pool(fs[-1],dates,tile)
        if self.spatial is not None:
            z=self.spatial(z.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(z)
        for j,(block,f) in enumerate(zip(self.up,fs[-2::-1])):
            _,_,c,h,w=f.shape
            a=F.interpolate(att.flatten(0,1),size=(h,w),mode='bilinear',align_corners=False).unflatten(0,(b,self.heads))
            f=f.view(b,t,self.heads,c//self.heads,h,w).permute(0,2,3,1,4,5)
            f=(f*a[:,:,None]).sum(3).reshape(b,c,h,w)
            z=block(z,f)
            if j==0 and aux:az=self.aux(z)
        out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class CompactTemporalPool(nn.Module):
    def __init__(self):
        super().__init__();self.pre=nn.LayerNorm(128);self.project=nn.Linear(128,256)
        self.keys=nn.Linear(256,64);self.query=nn.Parameter(torch.randn(16,4)*.5)
        self.tile=nn.Embedding(4,256);self.drop=nn.Dropout(.1)
        self.out=nn.Sequential(nn.Conv2d(256,128,1,bias=False),norm(128),nn.SiLU(),nn.Dropout2d(.1))
    def forward(self,x,dates,tile):
        b,t,c,h,w=x.shape;z=self.project(self.pre(x.permute(0,3,4,1,2)))
        freq=torch.exp(-torch.arange(0,16,2,device=x.device).float()/16*math.log(1000))
        phase=dates[:,:,None]*freq[None,None]
        pos=torch.stack([phase.sin(),phase.cos()],-1).flatten(-2).repeat(1,1,16)
        z=z+pos[:,None,None]+self.tile(tile)[:,None,None,None]*.1
        k=self.keys(z).reshape(b,h,w,t,16,4)
        att=((k*self.query).sum(-1)/2).permute(0,4,3,1,2).masked_fill((dates<-100)[:,None,:,None,None],-1e4).softmax(2)
        val=z.reshape(b,h,w,t,16,16).permute(0,4,5,3,1,2)
        out=(val*self.drop(att)[:,:,None]).sum(3).reshape(b,256,h,w)
        return self.out(out),att

class CompactUTAE(UTAE):
    def __init__(self,indices=False,**kw):
        nn.Module.__init__(self);self.indices=indices;self.heads=16;self.spatial=None
        self.enc=nn.ModuleList([ConvBlock(14 if indices else 10,64),ConvBlock(64,64,2),ConvBlock(64,64,2),ConvBlock(64,128,2)])
        self.pool=CompactTemporalPool()
        self.up=nn.ModuleList([UpBlock(128,64,64),UpBlock(64,64,32),UpBlock(32,64,32)])
        self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,19,1));self.aux=nn.Conv2d(64,19,1)

class MultiScaleUTAE(nn.Module):
    def __init__(self,width=32,indices=True,heads=8,**kw):
        super().__init__();self.indices=indices
        cs=[width,width*2,width*4,width*8]
        self.enc=nn.ModuleList([ConvBlock(14 if indices else 10,cs[0])]+[ConvBlock(cs[i-1],cs[i],2) for i in range(1,4)])
        self.pools=nn.ModuleList([TemporalPool(c,heads,8) for c in cs])
        self.up=nn.ModuleList([UpBlock(cs[3],cs[2],cs[2]),UpBlock(cs[2],cs[1],cs[1]),UpBlock(cs[1],cs[0],cs[0])])
        self.head=nn.Sequential(nn.Conv2d(cs[0],cs[0],3,padding=1),nn.SiLU(),nn.Conv2d(cs[0],19,1));self.aux=nn.Conv2d(cs[2],19,1)
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t=x.shape[:2];z=x.flatten(0,1);fs=[]
        for block,pool in zip(self.enc,self.pools):
            z=block(z);f,_=pool(z.unflatten(0,(b,t)),dates,tile);fs.append(f)
        z=fs[-1]
        for j,(block,f) in enumerate(zip(self.up,fs[-2::-1])):
            z=block(z,f)
            if j==0 and aux:az=self.aux(z)
        out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class SeasonUNet(nn.Module):
    def __init__(self,bins=18,backbone='resnet34',pretrained=False,indices=False,**kw):
        super().__init__()
        self.indices=indices;channels=14 if indices else 10
        from torchvision import models
        base=getattr(models,backbone)(weights=None)
        if pretrained:
            files={'resnet18':'resnet18-f37072fd.pth','resnet34':'resnet34-b627a593.pth','resnet50':'resnet50-11ad3fa6.pth'}
            base.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/'+files[backbone],map_location='cpu',weights_only=True))
        w=base.conv1.weight.data
        self.stem=nn.Sequential(nn.Conv2d(bins*channels,64,7,2,3,bias=False),base.bn1,base.relu)
        with torch.no_grad():
            self.stem[0].weight.copy_(w.mean(1,keepdim=True).repeat(1,bins*channels,1,1)*(3/(bins*channels)))
        self.e1=base.layer1;self.e2=base.layer2;self.e3=base.layer3;self.e4=base.layer4
        self.fine=nn.Sequential(nn.Conv2d(bins*channels,48,1,bias=False),norm(48),nn.SiLU(),ConvBlock(48,48))
        cs=[64,128,256,512] if backbone!='resnet50' else [256,512,1024,2048]
        self.up=nn.ModuleList([UpBlock(cs[3],cs[2],256),UpBlock(256,cs[1],128),UpBlock(128,cs[0],96),UpBlock(96,48,64)])
        self.head=nn.Conv2d(64,19,1);self.aux=nn.Conv2d(128,19,1)
        self.tile=nn.Embedding(4,cs[3])
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        x=x.flatten(1,2);fine=self.fine(x);a=self.e1(self.stem(x));b=self.e2(a);c=self.e3(b);d=self.e4(c)
        d=d+self.tile(tile)[:,:,None,None]*.05
        z=self.up[0](d,c);z=self.up[1](z,b)
        az=self.aux(z) if aux else None
        z=self.up[2](z,a);z=self.up[3](z,fine);out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class SmallSeasonUNet(nn.Module):
    def __init__(self,bins=18,indices=True,**kw):
        super().__init__();self.indices=indices
        self.stem=nn.Sequential(nn.Conv2d(bins*(14 if indices else 10),128,1,bias=False),norm(128),nn.SiLU(),nn.Conv2d(128,64,1,bias=False),norm(64),nn.SiLU())
        self.enc=nn.ModuleList([ConvBlock(64,64),ConvBlock(64,96,2),ConvBlock(96,160,2),ConvBlock(160,256,2)])
        self.up=nn.ModuleList([UpBlock(256,160,160),UpBlock(160,96,96),UpBlock(96,64,64)])
        self.dropout=nn.Dropout2d(.15);self.head=nn.Conv2d(64,19,1);self.aux=nn.Conv2d(160,19,1)
        self.tile=nn.Embedding(4,256)
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        z=self.stem(x.flatten(1,2));fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        z=self.dropout(z)+self.tile(tile)[:,:,None,None]*.1
        for j,(block,f) in enumerate(zip(self.up,fs[-2::-1])):
            z=block(z,f)
            if j==0 and aux:az=self.aux(z)
        out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class TemporalConvUNet(nn.Module):
    def __init__(self,bins=32,indices=True,**kw):
        super().__init__();self.indices=indices
        cs=[(14 if indices else 10)+3,32,64,96,128]
        self.temporal=nn.Sequential(*[nn.Sequential(nn.Conv3d(cs[i],cs[i+1],(3,1,1),stride=(1 if i==0 else 2,1,1),padding=(1,0,0),bias=False),norm(cs[i+1]),nn.SiLU()) for i in range(4)])
        self.stem=nn.Sequential(nn.Conv2d(128*math.ceil(bins/8),64,1,bias=False),norm(64),nn.SiLU())
        self.enc=nn.ModuleList([ConvBlock(64,64),ConvBlock(64,96,2),ConvBlock(96,160,2),ConvBlock(160,256,2)])
        self.up=nn.ModuleList([UpBlock(256,160,160),UpBlock(160,96,96),UpBlock(96,64,64)])
        self.head=nn.Conv2d(64,19,1);self.aux=nn.Conv2d(64,19,1);self.drop=nn.Dropout2d(.1)
        self.tile=nn.Embedding(4,256)
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t,c,h,w=x.shape;d=dates/430
        pos=torch.stack([(2*math.pi*d).sin(),(2*math.pi*d).cos(),d],2)[:,:,:,None,None].expand(-1,-1,-1,h,w)
        z=self.temporal(torch.cat([x,pos],2).transpose(1,2)).flatten(1,2)
        z=self.stem(z);az=self.aux(z) if aux else None;z=self.drop(z);fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        z=z+self.tile(tile)[:,:,None,None]*.1
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        return (out,az) if aux else out

class PreUTAE(UTAE):
    def __init__(self,backbone='resnet18',indices=False,depth=0,spatial_depth=0,pretrained=False,joint_depth=0,**kw):
        nn.Module.__init__(self)
        from torchvision import models
        base=getattr(models,backbone)(weights=None)
        if pretrained:
            file={'resnet18':'resnet18-f37072fd.pth','resnet34':'resnet34-b627a593.pth','resnet50':'resnet50-11ad3fa6.pth','resnet101':'resnet101-cd907fc2.pth'}[backbone]
            base.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/'+file,map_location='cpu',weights_only=True))
        self.indices=indices;self.heads=16
        channels=14 if indices else 10
        conv=nn.Conv2d(channels,64,7,1,3,bias=False)
        with torch.no_grad():
            conv.weight.copy_(base.conv1.weight.mean(1,keepdim=True).repeat(1,channels,1,1)*(3/channels))
            if backbone in ('resnet50','resnet101'):
                # Preserve the supplied RGB filters while allowing all bands to learn.
                conv.weight.zero_()
                for color,band in enumerate([2,1,0]):conv.weight[:,band].copy_(base.conv1.weight[:,color])
        self.enc=nn.ModuleList([nn.Sequential(conv,base.bn1,base.relu,base.layer1),base.layer2,base.layer3,base.layer4])
        if backbone in ('resnet50','resnet101'):
            self.feature_project=nn.ModuleList([nn.Sequential(nn.Conv2d(source,target,1,bias=False),norm(target),nn.SiLU()) for source,target in zip([256,512,1024,2048],[64,128,256,512])])
        self.pool=TemporalPool(512,16,depth=depth,joint_depth=joint_depth)
        self.spatial=nn.TransformerEncoder(nn.TransformerEncoderLayer(512,8,1024,dropout=.1,activation='gelu',batch_first=True,norm_first=True),spatial_depth,enable_nested_tensor=False) if spatial_depth else None
        self.up=nn.ModuleList([UpBlock(512,256,256),UpBlock(256,128,128),UpBlock(128,64,64)])
        self.head=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,19,1))
        self.aux=nn.Conv2d(256,19,1)

class PixelNorm(nn.Module):
    def __init__(self,c):
        super().__init__();self.weight=nn.Parameter(torch.ones(c));self.bias=nn.Parameter(torch.zeros(c))
    def forward(self,x):
        return F.layer_norm(x.permute(0,2,3,1),(x.shape[1],),self.weight,self.bias).permute(0,3,1,2)

class PreEffUTAE(UTAE):
    def __init__(self,indices=False,pretrained=False,**kw):
        nn.Module.__init__(self)
        from torchvision.models import efficientnet_b0
        base=efficientnet_b0(weights=None)
        if pretrained:
            base.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth',map_location='cpu',weights_only=True))
        self.indices=indices;self.heads=8;self.spatial=None
        channels=14 if indices else 10
        old=base.features[0][0]
        conv=nn.Conv2d(channels,32,3,1,1,bias=False)
        with torch.no_grad():conv.weight.copy_(old.weight.mean(1,keepdim=True).repeat(1,channels,1,1)*(3/channels))
        base.features[0][0]=conv
        self.enc=nn.ModuleList([base.features[:2],base.features[2],base.features[3],base.features[4:6],base.features[6:8]])
        self.pool=TemporalPool(320,8)
        self.up=nn.ModuleList([UpBlock(320,112,112),UpBlock(112,40,64),UpBlock(64,24,48),UpBlock(48,16,32)])
        self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,19,1))
        self.aux=nn.Conv2d(112,19,1)

class PixelTemporalUNet(nn.Module):
    def __init__(self,indices=True,pixel_width=128,pixel_norm=False,heads=8,temporal_conv=0,adaptive=False,season_norm=False,joint_depth=0,reconstruction=0,**kw):
        super().__init__();self.indices=indices
        nm=PixelNorm if pixel_norm else norm
        self.spectral=nn.Sequential(nn.Conv2d(14 if indices else 10,64,1,bias=False),nm(64),nn.SiLU(),nn.Conv2d(64,pixel_width,1,bias=False),nm(pixel_width),nn.SiLU())
        self.pool=TemporalPool(pixel_width,heads,adaptive=adaptive,season_norm=season_norm,joint_depth=joint_depth)
        self.context=nn.ModuleList([nn.Sequential(nn.Conv3d(pixel_width,pixel_width,(3,1,1),padding=(2**i,0,0),dilation=(2**i,1,1),groups=pixel_width,bias=False),norm(pixel_width),nn.SiLU(),nn.Conv3d(pixel_width,pixel_width,1,bias=False),norm(pixel_width)) for i in range(temporal_conv)])
        self.enc=nn.ModuleList([ConvBlock(pixel_width,64),ConvBlock(64,96,2),ConvBlock(96,160,2),ConvBlock(160,256,2)])
        self.up=nn.ModuleList([UpBlock(256,160,160),UpBlock(160,96,96),UpBlock(96,64,64)])
        self.head=nn.Conv2d(64,19,1);self.aux=nn.Conv2d(pixel_width,19,1)
        self.reconstruction=nn.Conv2d(pixel_width,180,1) if reconstruction else None
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t=x.shape[:2]
        z=self.spectral(x.flatten(0,1)).unflatten(0,(b,t))
        if len(self.context):
            z=z.transpose(1,2)
            for block in self.context:z=F.silu(z+block(z))
            z=z.transpose(1,2).contiguous()
        z,_=self.pool(z,dates,tile);az=self.aux(z) if aux else None
        rz=self.reconstruction(z) if aux and self.reconstruction is not None else None
        fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        if aux and rz is not None:return out,az,rz
        return (out,az) if aux else out

class PixelTransformerUNet(PixelTemporalUNet):
    def __init__(self,depth=2,pixel_width=128,temporal_chunk_size=32768,**kw):
        super().__init__(pixel_width=pixel_width,**kw)
        self.time_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(pixel_width,4,pixel_width*2,dropout=.1,activation='gelu',batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.time_position=nn.Sequential(nn.Linear(33,pixel_width),nn.SiLU(),nn.Linear(pixel_width,pixel_width))
        self.temporal_chunk_size=temporal_chunk_size
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t,_,h,w=x.shape
        z=self.spectral(x.flatten(0,1)).unflatten(0,(b,t))
        phase=dates[:,:,None]*torch.arange(1,17,device=x.device)[None,None]*(2*math.pi/430)
        pos=self.time_position(torch.cat([phase.sin(),phase.cos(),dates[:,:,None]/200-1],-1))
        z=z.permute(0,3,4,1,2).reshape(b*h*w,t,-1)
        z=z+pos[:,None,None].expand(-1,h,w,-1,-1).reshape_as(z)
        mask=(dates<-100)[:,None,None].expand(-1,h,w,-1).reshape(b*h*w,t)
        # Chunking limits inference memory for a full 128 x 128 patch.
        chunks=[]
        for start in range(0,len(z),self.temporal_chunk_size):chunks.append(self.time_encoder(z[start:start+self.temporal_chunk_size],src_key_padding_mask=mask[start:start+self.temporal_chunk_size]))
        z=torch.cat(chunks).reshape(b,h,w,t,-1).permute(0,3,4,1,2).contiguous()
        z,_=self.pool(z,dates,tile);az=self.aux(z) if aux else None;fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        return (out,az) if aux else out

class PixelSpatialTransformer(PixelTemporalUNet):
    """Adapt learned temporal features with global context at 16-pixel resolution."""
    def __init__(self,spatial_depth=2,**kw):
        super().__init__(**kw)
        block=nn.TransformerEncoderLayer(256,8,512,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.spatial_context=nn.TransformerEncoder(block,max(1,spatial_depth),enable_nested_tensor=False)
        self.spatial_gate=nn.Parameter(torch.tensor(-3.))
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t=x.shape[:2]
        z=self.spectral(x.flatten(0,1)).unflatten(0,(b,t))
        z,_=self.pool(z,dates,tile);az=self.aux(z) if aux else None;fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        context=self.spatial_context(z.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(z)
        z=z+self.spatial_gate.sigmoid()*(context-z)
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        return (out,az) if aux else out

class SeasonalRecurrentUNet(PixelTemporalUNet):
    def __init__(self,pixel_width=128,**kw):
        super().__init__(pixel_width=pixel_width,**kw)
        self.recurrent=nn.GRU(pixel_width,pixel_width//2,batch_first=True,bidirectional=True)
        self.recurrent_project=nn.Linear(pixel_width,pixel_width)
        self.recurrent_position=nn.Sequential(nn.Linear(3,pixel_width),nn.SiLU(),nn.Linear(pixel_width,pixel_width))
    def forward(self,x,dates,tile,aux=False):
        if self.indices:x=add_indices(x)
        b,t,_,h,w=x.shape
        z=self.spectral(x.flatten(0,1)).unflatten(0,(b,t))
        phase=dates/430
        pos=self.recurrent_position(torch.stack([phase,(2*math.pi*phase).sin(),(2*math.pi*phase).cos()],-1))
        z=z.permute(0,3,4,1,2).reshape(b*h*w,t,-1)
        z=z+pos[:,None,None].expand(-1,h,w,-1,-1).reshape_as(z)
        pieces=[]
        for start in range(0,len(z),32768):
            result,_=self.recurrent(z[start:start+32768]);pieces.append(result)
        z=self.recurrent_project(torch.cat(pieces))+z
        z=z.reshape(b,h,w,t,-1).permute(0,3,4,1,2).contiguous()
        z,_=self.pool(z,dates,tile);az=self.aux(z) if aux else None;fs=[]
        for enc in self.enc:z=enc(z);fs.append(z)
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        return (out,az) if aux else out

class DinoSeasonUNet(SeasonUNet):
    transformed_features=True
    feature_signature='sat493m_last_256'
    def __init__(self,**kw):
        super().__init__(**kw)
        self.dino_project=nn.Sequential(nn.Conv2d(1024,128,1,bias=False),norm(128),nn.SiLU())
        self.dino_fuse=ConvBlock(6*128,256)
        self.fuse_c=ConvBlock(512,256)
        self.fuse_d=ConvBlock(768,512)
        self._encoder=None
    def get_encoder(self,device):
        if self._encoder is None:
            from transformers import AutoModel
            encoder=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True).to(device).eval()
            for p in encoder.parameters():p.requires_grad_(False)
            # Deliberately outside the trained module's state dict; identical supplied weights at inference.
            object.__setattr__(self,'_encoder',encoder)
        return self._encoder
    @torch.no_grad()
    def extract(self,x):
        from temporal_data import MEAN,STD
        dev=x.device
        raw=x[:,[1,4,7,10,13,16]]*torch.as_tensor(STD,device=dev)[None,None,:,None,None]+torch.as_tensor(MEAN,device=dev)[None,None,:,None,None]
        rgb=(raw[:,:,[2,1,0]]/3000).clamp(0,1).flatten(0,1)
        size=getattr(self,'dino_size',256)
        rgb=F.interpolate(rgb,size=(size,size),mode='bilinear',align_corners=False)
        rgb=(rgb-torch.tensor([.430,.411,.296],device=dev)[None,:,None,None])/torch.tensor([.213,.156,.143],device=dev)[None,:,None,None]
        out=self.get_encoder(dev)(pixel_values=rgb).last_hidden_state[:,5:]
        return out.transpose(1,2).reshape(x.shape[0],6,1024,size//16,size//16)
    def forward(self,x,dates,tile,aux=False,features=None):
        if features is None:features=self.extract(x)
        if self.indices:x=add_indices(x)
        b=features.shape[0]
        f=self.dino_project(features.flatten(0,1).to(x.dtype)).reshape(b,6*128,16,16)
        f=self.dino_fuse(f)
        x=x.flatten(1,2);fine=self.fine(x);a=self.e1(self.stem(x));bb=self.e2(a);c=self.e3(bb)
        c=self.fuse_c(torch.cat([c,f],1));d=self.e4(c)
        d=self.fuse_d(torch.cat([d,F.avg_pool2d(f,2)],1))+self.tile(tile)[:,:,None,None]*.05
        z=self.up[0](d,c);z=self.up[1](z,bb)
        az=self.aux(z) if aux else None
        z=self.up[2](z,a);z=self.up[3](z,fine);out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class UTAEDino(UTAE):
    transformed_features=True
    feature_signature='sat493m_last_256'
    def __init__(self,width=48,**kw):
        super().__init__(width=width,**kw)
        self._encoder=None
        self.dino_project=nn.Sequential(nn.Conv2d(1024,32,1,bias=False),norm(32),nn.SiLU())
        self.dino_fuse=ConvBlock(192,width*8)
        self.fusion_gate=nn.Parameter(torch.tensor(-2.))
    get_encoder=DinoSeasonUNet.get_encoder
    extract=DinoSeasonUNet.extract
    def forward(self,x,dates,tile,aux=False,features=None,composites=None):
        if features is None:features=self.extract(composites)
        b,t=x.shape[:2]
        f=self.dino_project(features.flatten(0,1).to(x.dtype)).reshape(b,192,16,16)
        f=self.dino_fuse(f)
        if self.indices:x=add_indices(x)
        z=x.flatten(0,1);fs=[]
        for block in self.enc:
            z=block(z);fs.append(z.unflatten(0,(b,t)))
        z,att=self.pool(fs[-1],dates,tile)
        z=z+self.fusion_gate.sigmoid()*f
        if self.spatial is not None:
            z=self.spatial(z.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(z)
        for j,(block,f) in enumerate(zip(self.up,fs[-2::-1])):
            _,_,c,h,w=f.shape
            a=F.interpolate(att.flatten(0,1),size=(h,w),mode='bilinear',align_corners=False).unflatten(0,(b,self.heads))
            f=f.view(b,t,self.heads,c//self.heads,h,w).permute(0,2,3,1,4,5)
            f=(f*a[:,:,None]).sum(3).reshape(b,c,h,w)
            z=block(z,f)
            if j==0 and aux:az=self.aux(z)
        out=self.head(z)
        return (out,F.interpolate(az,size=out.shape[-2:],mode='bilinear',align_corners=False)) if aux else out

class PixelDino(PixelTemporalUNet):
    transformed_features=True
    feature_signature='sat493m_last_512'
    def __init__(self,dino_size=512,**kw):
        super().__init__(**kw);self._encoder=None;self.dino_size=dino_size
        self.dino_project=nn.Sequential(nn.Conv2d(1024,32,1,bias=False),norm(32),nn.SiLU())
        self.dino_fuse=ConvBlock(192,160)
        self.dino_merge=ConvBlock(320,160)
        self.dino_gate=nn.Parameter(torch.tensor(-3.))
    get_encoder=DinoSeasonUNet.get_encoder
    extract=DinoSeasonUNet.extract
    def forward(self,x,dates,tile,aux=False,features=None,composites=None):
        if features is None:features=self.extract(composites)
        b,t=x.shape[:2];s=features.shape[-1]
        f=self.dino_project(features.flatten(0,1).to(x.dtype)).reshape(b,-1,s,s)
        f=self.dino_fuse(f)
        if self.indices:x=add_indices(x)
        z=self.spectral(x.flatten(0,1)).unflatten(0,(b,t))
        z,_=self.pool(z,dates,tile);az=self.aux(z) if aux else None;fs=[]
        for j,enc in enumerate(self.enc):
            z=enc(z)
            if j==2:z=z+self.dino_gate.sigmoid()*(self.dino_merge(torch.cat([z,F.interpolate(f,size=z.shape[-2:],mode='bilinear',align_corners=False)],1))-z)
            fs.append(z)
        for block,f in zip(self.up,fs[-2::-1]):z=block(z,f)
        out=self.head(z)
        return (out,az) if aux else out

class PixelMultiDino(PixelDino):
    canonical_features=True
    feature_signature='sat493m_layers6_12_18_24_512'
    def __init__(self,**kw):
        super().__init__(**kw)
        self.dino_project=nn.Sequential(nn.Conv2d(4096,64,1,bias=False),norm(64),nn.SiLU())
        self.dino_fuse=ConvBlock(384,160)
    @torch.no_grad()
    def extract(self,x):
        from temporal_data import MEAN,STD
        dev=x.device
        raw=x[:,[1,4,7,10,13,16]]*torch.as_tensor(STD,device=dev)[None,None,:,None,None]+torch.as_tensor(MEAN,device=dev)[None,None,:,None,None]
        rgb=(raw[:,:,[2,1,0]]/3000).clamp(0,1).flatten(0,1)
        rgb=F.interpolate(rgb,size=(512,512),mode='bilinear',align_corners=False)
        rgb=(rgb-torch.tensor([.430,.411,.296],device=dev)[None,:,None,None])/torch.tensor([.213,.156,.143],device=dev)[None,:,None,None]
        out=self.get_encoder(dev)(pixel_values=rgb,output_hidden_states=True)
        features=[F.layer_norm(out.hidden_states[j][:,5:],(1024,)) for j in [6,12,18,24]]
        return torch.cat(features,-1).transpose(1,2).reshape(x.shape[0],6,4096,32,32)

class PixelMultiNIRDino(PixelMultiDino):
    feature_signature='sat493m_layers6_12_18_24_512_nir_swir_red'
    @torch.no_grad()
    def extract(self,x):
        from temporal_data import MEAN,STD
        dev=x.device
        raw=x[:,[1,4,7,10,13,16]]*torch.as_tensor(STD,device=dev)[None,None,:,None,None]+torch.as_tensor(MEAN,device=dev)[None,None,:,None,None]
        scales=torch.tensor([6000.,4500.,3000.],device=dev)[None,None,:,None,None]
        rgb=(raw[:,:,[6,8,2]]/scales).clamp(0,1).flatten(0,1)
        rgb=F.interpolate(rgb,size=(512,512),mode='bilinear',align_corners=False)
        rgb=(rgb-torch.tensor([.430,.411,.296],device=dev)[None,:,None,None])/torch.tensor([.213,.156,.143],device=dev)[None,:,None,None]
        out=self.get_encoder(dev)(pixel_values=rgb,output_hidden_states=True)
        features=[F.layer_norm(out.hidden_states[j][:,5:],(1024,)) for j in [6,12,18,24]]
        return torch.cat(features,-1).transpose(1,2).reshape(x.shape[0],6,4096,32,32)

class PixelMultiDino2(PixelMultiDino):
    feature_signature='dinov2_layers6_12_18_24_448'
    def get_encoder(self,device):
        if self._encoder is None:
            from transformers import AutoModel
            encoder=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov2-large',local_files_only=True).to(device).eval()
            for p in encoder.parameters():p.requires_grad_(False)
            object.__setattr__(self,'_encoder',encoder)
        return self._encoder
    @torch.no_grad()
    def extract(self,x):
        from temporal_data import MEAN,STD
        dev=x.device
        raw=x[:,[1,4,7,10,13,16]]*torch.as_tensor(STD,device=dev)[None,None,:,None,None]+torch.as_tensor(MEAN,device=dev)[None,None,:,None,None]
        rgb=(raw[:,:,[2,1,0]]/3000).clamp(0,1).flatten(0,1)
        rgb=F.interpolate(rgb,size=(448,448),mode='bilinear',align_corners=False)
        rgb=(rgb-torch.tensor([.485,.456,.406],device=dev)[None,:,None,None])/torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
        out=self.get_encoder(dev)(pixel_values=rgb,output_hidden_states=True)
        features=[F.layer_norm(out.hidden_states[j][:,1:],(1024,)) for j in [6,12,18,24]]
        return torch.cat(features,-1).transpose(1,2).reshape(x.shape[0],6,4096,32,32)

class LoRALinear(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base;self.scale=2.
        self.lora_a=nn.Linear(base.in_features,rank,bias=False)
        self.lora_b=nn.Linear(rank,base.out_features,bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight,a=math.sqrt(5));nn.init.zeros_(self.lora_b.weight)
    def forward(self,x):return self.base(x)+self.lora_b(self.lora_a(x))*self.scale

class DinoLoraUNet(DinoSeasonUNet):
    transformed_features=False
    def __init__(self,**kw):
        super().__init__(**kw)
        from transformers import AutoModel
        self.encoder=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True)
        for p in self.encoder.parameters():p.requires_grad_(False)
        for layer in self.encoder.model.layer:
            for name in ['q_proj','v_proj']:
                setattr(layer.attention,name,LoRALinear(getattr(layer.attention,name)))
    def extract(self,x):
        from temporal_data import MEAN,STD
        dev=x.device
        raw=x[:,[1,4,7,10,13,16]]*torch.as_tensor(STD,device=dev)[None,None,:,None,None]+torch.as_tensor(MEAN,device=dev)[None,None,:,None,None]
        rgb=(raw[:,:,[2,1,0]]/3000).clamp(0,1).flatten(0,1)
        rgb=F.interpolate(rgb,size=(256,256),mode='bilinear',align_corners=False)
        rgb=(rgb-torch.tensor([.430,.411,.296],device=dev)[None,:,None,None])/torch.tensor([.213,.156,.143],device=dev)[None,:,None,None]
        out=self.encoder(pixel_values=rgb).last_hidden_state[:,5:]
        return out.transpose(1,2).reshape(x.shape[0],6,1024,16,16)

def load_weights(model,state):
    if isinstance(model,PixelSpatialTransformer):
        result=model.load_state_dict(state,strict=False)
        bad=[k for k in result.missing_keys if not k.startswith(('spatial_context.','spatial_gate'))]
        if bad or result.unexpected_keys:raise RuntimeError(f'Invalid checkpoint: {bad} {result.unexpected_keys}')
    elif isinstance(model,DinoLoraUNet):
        result=model.load_state_dict(state,strict=False)
        bad=[k for k in result.missing_keys if not k.startswith('encoder.')]
        if bad or result.unexpected_keys:raise RuntimeError(f'Invalid checkpoint: {bad} {result.unexpected_keys}')
    elif isinstance(model,(UTAEDino,PixelDino)):
        result=model.load_state_dict(state,strict=False)
        bad=[k for k in result.missing_keys if not k.startswith(('dino_','fusion_gate'))]
        if bad or result.unexpected_keys:raise RuntimeError(f'Invalid checkpoint: {bad} {result.unexpected_keys}')
    elif isinstance(model,PixelTemporalUNet) and model.reconstruction is not None:
        result=model.load_state_dict(state,strict=False)
        bad=[k for k in result.missing_keys if not k.startswith('reconstruction.')]
        if bad or result.unexpected_keys:raise RuntimeError(f'Invalid checkpoint: {bad} {result.unexpected_keys}')
    else:model.load_state_dict(state)

def build_model(config,pretrained=False):
    return {'utae':UTAE,'multi':MultiScaleUTAE,'compact':CompactUTAE,'preutae':PreUTAE,'preeff':PreEffUTAE,'pixel':PixelTemporalUNet,'seasonpixel':PixelTemporalUNet,'seasonrecurrent':SeasonalRecurrentUNet,'pixeltransformer':PixelTransformerUNet,'pixelspatial':PixelSpatialTransformer,'pixeldino':PixelDino,'pixelmultidino':PixelMultiDino,'pixelmultinirdino':PixelMultiNIRDino,'pixelmultidino2':PixelMultiDino2,'season':SeasonUNet,'smallseason':SmallSeasonUNet,'tcn':TemporalConvUNet,'dino':DinoSeasonUNet,'dinolora':DinoLoraUNet,'utaedino':UTAEDino}[config['kind']](**config,pretrained=pretrained)
