"""Joint semantic prediction and self-supervised seasonal reconstruction."""
from torch import nn
from utae import UTAE
from seasonal import conv

class MultiUTAE(UTAE):
    def __init__(self,width=48,**kwargs):
        super().__init__(width=width,**kwargs)
        self.reconstruction_head=nn.Sequential(conv(width,width),nn.Conv2d(width,378,1))
    def reconstruct(self,x,dates):
        _,features=super().forward(x,dates,return_features=True)
        return self.reconstruction_head(features)
