import torch
from torch import nn

class PixelBlock(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(width,width,1,bias=False),nn.BatchNorm2d(width),nn.GELU(),nn.Dropout(dropout),nn.Conv2d(width,width,1,bias=False),nn.BatchNorm2d(width))
    def forward(self,x):return torch.nn.functional.gelu(x+self.net(x))

class PixelNet(nn.Module):
    def __init__(self,in_channels=378,width=256,dropout=.2,**kwargs):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(in_channels,width,1,bias=False),nn.BatchNorm2d(width),nn.GELU(),
            PixelBlock(width,dropout),PixelBlock(width,dropout),PixelBlock(width,dropout),nn.Conv2d(width,19,1))
    def forward(self,x,aux=False):
        y=self.net(x)
        return (y,y) if aux else y
