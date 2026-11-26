"""Independent frozen DINOv2 image features, mapped onto the stereo model's 1/16 grid."""
import torch
import torch.nn as nn
import torch.nn.functional as F
class DinoV2Features(nn.Module):
 def __init__(self):
  super().__init__()
  from transformers import AutoModel
  self.net=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov2-large',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
  self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1),persistent=False);self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1),persistent=False)
 @torch.inference_mode()
 def forward(self,x):
  h,w=x.shape[-2:];nh=max(14,round(h/14)*14);nw=max(14,round(w/14)*14)
  x=(x*.18+.5).clamp(0,1).repeat(1,3,1,1);x=F.interpolate(x,size=(nh,nw),mode='bilinear',align_corners=False);x=(x-self.mean)/self.std
  with torch.autocast('cuda',dtype=torch.bfloat16):out=self.net(pixel_values=x,output_hidden_states=True)
  mid=F.layer_norm(out.hidden_states[12][:,1:].float(),(1024,));last=out.last_hidden_state[:,1:].float()
  z=torch.cat([mid,last],-1).transpose(1,2).reshape(x.shape[0],2048,nh//14,nw//14)
  return F.interpolate(z,size=(h//16,w//16),mode='bilinear',align_corners=False)
