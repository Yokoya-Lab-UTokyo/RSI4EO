"""ImageNet residual encoder with multispectral input and seasonal attention."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from utae import UTAE,TemporalAttention
from seasonal import Block,conv


class ResNetTAE(nn.Module):
    def __init__(self,width=48,heads=8,n_outputs=19,**kwargs):
        super().__init__();self.heads=heads
        self.encoder=resnet34(weights=None)
        self.encoder.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',map_location='cpu',weights_only=True))
        old=self.encoder.conv1
        self.encoder.conv1=nn.Conv2d(14,64,7,1,3,bias=False)
        with torch.no_grad():
            self.encoder.conv1.weight.zero_()
            self.encoder.conv1.weight[:,[2,1,0]]=old.weight
        self.encoder.fc=nn.Identity()
        self.detail=nn.Sequential(conv(14,width),Block(width,width))
        self.attention=TemporalAttention(512,heads)
        self.bottleneck=nn.Sequential(Block(512,256),nn.Dropout2d(.15))
        self.dec3=Block(512,192);self.dec2=Block(320,128);self.dec1=Block(192,64)
        self.dec0=Block(64+width,width)
        self.head=nn.Sequential(conv(width,width),nn.Conv2d(width,n_outputs,1))
        self.register_buffer('band_mean',torch.tensor([1166,1376,1429,1765,2719,3064,3206,3319,2423,1639])[None,:,None,None])
        self.register_buffer('band_std',torch.tensor([1943,1882,1959,1867,1755,1769,1785,1768,1459,1299])[None,:,None,None])
        self.register_buffer('rgb_mean',torch.tensor([.406,.456,.485])[None,:,None,None])
        self.register_buffer('rgb_std',torch.tensor([.225,.224,.229])[None,:,None,None])
    aggregate=UTAE.aggregate
    def forward(self,x,dates,return_features=False):
        b,t,c,h,w=x.shape;valid=(dates>=-1000).flatten()
        inp=x.flatten(0,1)[valid]
        detail=self.detail(inp)
        rgb=((inp[:,:3]*self.band_std[:,:3]+self.band_mean[:,:3])/3000).clamp(0,1).pow(.65)
        inp=torch.cat([(rgb-self.rgb_mean)/self.rgb_std,inp[:,3:]],1)
        enc=self.encoder
        z=enc.relu(enc.bn1(enc.conv1(inp)))
        d1=enc.layer1(enc.maxpool(z));d2=enc.layer2(d1);d3=enc.layer3(d2);d4=enc.layer4(d3)
        def dense(z):
            a=z.new_zeros(b*t,*z.shape[1:]);a[valid]=z;return a
        detail,d1,d2,d3,d4=[dense(z) for z in [detail,d1,d2,d3,d4]]
        attn=self.attention(d4.unflatten(0,(b,t)),dates)
        detail,d1,d2,d3,d4=[self.aggregate(z,attn,b,t) for z in [detail,d1,d2,d3,d4]]
        z=self.bottleneck(d4)
        up=lambda q,skip:F.interpolate(q,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        for decoder,skip in [(self.dec3,d3),(self.dec2,d2),(self.dec1,d1),(self.dec0,detail)]:
            z=decoder(torch.cat([up(z,skip),skip],1))
        logits=self.head(z)
        return (logits,z) if return_features else logits
    def optimizer_groups(self):
        return [dict(params=[p for n,p in self.named_parameters() if n.startswith('encoder.')],scale=.25),
                dict(params=[p for n,p in self.named_parameters() if not n.startswith('encoder.')],scale=1.)]
