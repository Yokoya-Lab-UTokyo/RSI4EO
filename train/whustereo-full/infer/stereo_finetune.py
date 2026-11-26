"""Full-image stereo adaptation of the final DINOv3 satellite transformer blocks."""
import torch
import torch.nn.functional as F
from stereo_dino import StereoDino
from dino_features import DinoFeatures

class StereoFine(StereoDino):
    def __init__(self,backbone='resnet18',channels=16,pretrained=True,refine=True,layers=2):
        super().__init__(backbone,channels,pretrained,refine)
        self.config['layers']=layers
        self.dino_encoder=DinoFeatures()
        # Keep FP32 master weights only for the adapted layers. Frozen weights stay BF16.
        for block in self.dino_encoder.net.model.layer[-layers:]:block.float().requires_grad_(True)
        self.dino_encoder.net.norm.float().requires_grad_(True)
    def encode(self,x):
        x=(x*.18+.5).clamp(0,1).repeat(1,3,1,1)
        x=(x-self.dino_encoder.mean)/self.dino_encoder.std
        h,w=x.shape[-2:]
        out=self.dino_encoder.net(pixel_values=x,output_hidden_states=True)
        mid=F.layer_norm(out.hidden_states[12][:,5:].float(),(1024,));last=out.last_hidden_state[:,5:].float()
        return torch.cat([mid,last],-1).transpose(1,2).reshape(x.shape[0],2048,h//16,w//16)
    def forward(self,left,right,return_prob=False):
        b=left.shape[0];features=self.encode(torch.cat([left,right],0))
        return super().forward(left,right,features[:b],features[b:],return_prob)
