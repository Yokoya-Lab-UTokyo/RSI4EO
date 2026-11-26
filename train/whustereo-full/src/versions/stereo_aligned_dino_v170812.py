"""Satellite context fusion with aligned correspondence supervision and a wide disparity range."""
import torch
from stereo_dino import StereoDino
class StereoAlignedDino(StereoDino):
    def __init__(self,backbone='resnet34',channels=24,pretrained=True,refine=True):
        super().__init__(backbone,channels,pretrained,refine)
        self.dmin,self.dmax=-40,24;self.base_min,self.base_max=-40,24
        self.candidates=torch.arange(-40,24,dtype=torch.float32).reshape(1,64,1,1)
