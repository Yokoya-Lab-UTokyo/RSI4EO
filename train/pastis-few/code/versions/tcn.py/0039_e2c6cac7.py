import torch
from torch import nn
from features import N_TIME,N_BANDS
from seasonal import SeasonalNet,conv

class TemporalStem(nn.Module):
    def __init__(self,dropout=.15):
        super().__init__()
        self.temporal=nn.Sequential(
            nn.Conv3d(N_BANDS,32,(3,1,1),padding=(1,0,0),bias=False),nn.BatchNorm3d(32),nn.GELU(),
            nn.Conv3d(32,64,(3,1,1),stride=(2,1,1),padding=(1,0,0),bias=False),nn.BatchNorm3d(64),nn.GELU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(64,64,(3,1,1),stride=(2,1,1),padding=(1,0,0),bias=False),nn.BatchNorm3d(64),nn.GELU())
        self.project=nn.Sequential(conv(64*((N_TIME+3)//4),128,1),nn.Dropout2d(dropout),conv(128,128,1))
    def forward(self,x):
        b,c,h,w=x.shape
        z=x.reshape(b,N_TIME,N_BANDS,h,w).transpose(1,2)
        z=self.temporal(z).flatten(1,2)
        return self.project(z)

class TCNNet(SeasonalNet):
    def __init__(self,dropout=.15,**kwargs):
        super().__init__(dropout=dropout,**kwargs)
        self.stem=TemporalStem(dropout)
