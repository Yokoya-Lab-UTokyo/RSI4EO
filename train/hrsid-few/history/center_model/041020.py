"""Dense neural ship centers and boxes, complemented by a semantic mask loss."""
import torch
from torch import nn
from seg_model import ShipUNet
class CenterNet(ShipUNet):
    def __init__(self,pretrained=True):
        super().__init__(pretrained,'r34')
        del self.raw,self.up0,self.head
        self.head=nn.Sequential(nn.Conv2d(48,64,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(64,6,1))
        nn.init.constant_(self.head[-1].bias,0);self.head[-1].bias.data[0]=-4.6
    def forward(self,x):
        x=(x-self.mean)/self.std;e=self.enc
        x0=e.relu(e.bn1(e.conv1(x)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        return self.head(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0))
