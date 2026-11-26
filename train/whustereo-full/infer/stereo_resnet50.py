"""Independent ResNet-50 V2 encoder for the aligned learned stereo matcher."""
from torchvision.models import resnet50
import torch
import torch.nn as nn
from stereo import Feature,conv2
from stereo_aligned import StereoAligned
class Res50Feature(Feature):
 def __init__(self,pretrained=True):
  super().__init__('resnet18',False);net=resnet50(weights=None)
  if pretrained:net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet50-11ad3fa6.pth',map_location='cpu',weights_only=True))
  self.stem=nn.Sequential(net.conv1,net.bn1,net.relu);self.pool=net.maxpool;self.layer1,self.layer2,self.layer3,self.layer4=net.layer1,net.layer2,net.layer3,net.layer4
  self.lateral=nn.ModuleList([conv2(c,32,1) for c in (256,512,1024,2048)])
class StereoRes50(StereoAligned):
 def __init__(self,backbone='resnet50',channels=24,pretrained=True,refine=True):
  super().__init__('resnet18',channels,False,refine);self.features=Res50Feature(pretrained);self.config['backbone']='resnet50'
