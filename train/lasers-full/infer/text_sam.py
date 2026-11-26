import torch
from torch import nn
class TextProjection(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.LayerNorm(5120),nn.Linear(5120,512),nn.GELU(),nn.Linear(512,256));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x)
