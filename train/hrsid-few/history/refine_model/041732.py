import torch
from torch import nn
from seg_model import ShipUNet

class Refiner(ShipUNet):
    def __init__(self,pretrained=True,arch="r18"):
        super().__init__(pretrained,arch)
        self.quality=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,128),nn.ReLU(),nn.Linear(128,1))
        self._feature=None
        self.enc.layer4.register_forward_hook(self._capture)
    def _capture(self,module,inputs,output):self._feature=output
    def forward(self,x):
        mask=super().forward(x)[:,:1]
        quality=self.quality(self._feature)
        self._feature=None
        return mask,quality
