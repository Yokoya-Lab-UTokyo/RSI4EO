import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34,resnet18,resnet50

class Block(nn.Sequential):
    def __init__(self,cin,cout):
        super().__init__(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True))
class Up(nn.Module):
    def __init__(self,ci,skip,co):
        super().__init__();self.conv=Block(ci+skip,co)
    def forward(self,x,s):return self.conv(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
class ShipUNet(nn.Module):
    def __init__(self,pretrained=True,arch='r34'):
        super().__init__()
        if arch=='r34':
            self.enc=resnet34(weights=None);path='resnet34-b627a593.pth';cc=[64,64,128,256,512]
        elif arch=='r18':
            self.enc=resnet18(weights=None);path='resnet18-f37072fd.pth';cc=[64,64,128,256,512]
        else:
            self.enc=resnet50(weights=None);path='resnet50-11ad3fa6.pth';cc=[64,256,512,1024,2048]
        if pretrained:self.enc.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/'+path,map_location='cpu',weights_only=True))
        del self.enc.fc
        self.up4=Up(cc[4],cc[3],256);self.up3=Up(256,cc[2],128);self.up2=Up(128,cc[1],64);self.up1=Up(64,cc[0],48)
        self.raw=Block(3,16);self.up0=Up(48,16,32);self.head=nn.Conv2d(32,2,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        raw=self.raw(x);x=(x-self.mean)/self.std;e=self.enc
        x0=e.relu(e.bn1(e.conv1(x)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        return self.head(self.up0(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0),raw))
