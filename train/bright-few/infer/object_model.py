"""A neural damage classifier conditioned on an individual building footprint."""
import torch
from torch import nn
import torch.nn.functional as F
from advanced_model import ResEncoder,Conv

class ObjectNet(nn.Module):
 def __init__(self,pretrained=False,dropout=.4,use_dino=False,optical_drop=0.,ordinal=False,attentive=False,expected_sar=False,foundation='v3'):
  super().__init__()
  self.opt=ResEncoder(18,pretrained);self.sar=ResEncoder(34,pretrained)
  self.oproj=nn.ModuleList([Conv(c,64,1) for c in [64,128,256,512]])
  self.sproj=nn.ModuleList([Conv(c,64,1) for c in [64,128,256,512]])
  self.event=nn.Embedding(14,16)
  self.use_dino=use_dino
  self.optical_drop=optical_drop
  self.ordinal=ordinal
  self.attentive=attentive
  self.expected_sar=expected_sar
  self.foundation=foundation
  if foundation not in ('v2','v3'):raise ValueError(foundation)
  if attentive and not use_dino:raise ValueError('Attentive matching requires paired DINO features')
  if expected_sar:
   if not use_dino:raise ValueError('Expected SAR features require DINO optical features')
   if foundation!='v3':raise ValueError('Expected SAR features were trained in the DINOv3 feature space')
   from expected_sar import ExpectedSar
   from advanced_model import SwinSarEncoder
   self.expected_head=ExpectedSar().requires_grad_(False)
   self.expected_encoder=SwinSarEncoder(False).requires_grad_(False)
   self.expected_projection=nn.Sequential(nn.Linear(1540,256),nn.LayerNorm(256),nn.GELU())
  self.head=nn.Sequential(nn.Linear(1042+(5120 if use_dino else 0)+(2048 if attentive else 0)+(256 if expected_sar else 0),384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(dropout),nn.Linear(384,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,1 if ordinal else 3))
  if ordinal:
   self.width=nn.Embedding(14,1);nn.init.constant_(self.width.weight,1.85458654)
  self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
  if use_dino:
   from transformers import AutoModel
   from transformers.utils import logging
   logging.disable_progress_bar()
   path='/opt/checkpoints/hf/dinov2-large' if foundation=='v2' else '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'
   self.dino=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').requires_grad_(False)
   self.sdino=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').requires_grad_(False)
   self.register_buffer('dmean',torch.tensor([.485,.456,.406] if foundation=='v2' else [.430,.411,.296])[None,:,None,None]);self.register_buffer('dstd',torch.tensor([.229,.224,.225] if foundation=='v2' else [.213,.156,.143])[None,:,None,None])
   self.register_buffer('center',torch.zeros(1,1024,1,1))
 def train(self,mode=True):
  super().train(mode)
  for enc in (self.opt,self.sar):
   for module in enc.modules():
    if isinstance(module,nn.BatchNorm2d):module.eval()
  if self.use_dino:self.dino.eval();self.sdino.eval()
  if self.expected_sar:self.expected_head.eval();self.expected_encoder.eval()
  return self
 def forward(self,x,event,geometry):
  mask=x[:,4:5].float();sar=x[:,3:4]
  mu=sar.mean((-2,-1),keepdim=True);sd=sar.std((-2,-1),keepdim=True).clamp_min(.06)
  so=torch.cat([sar,((sar-mu)/sd*.2+.45).clamp(0,1),F.avg_pool2d(sar,5,1,2)],1)
  op=self.opt((x[:,:3]-self.mean)/self.std);sp=self.sar((so-self.mean)/self.std)
  parts=[];keep=1.
  if self.training and self.optical_drop:
   keep=(torch.rand(len(x),1,device=x.device)>self.optical_drop).float()/(1-self.optical_drop)
  for branch,(feats,projs) in enumerate([(op,self.oproj),(sp,self.sproj)]):
   for feat,proj in zip(feats[1:],projs):
    f=proj(feat);m=F.interpolate(mask,size=f.shape[-2:],mode='area')
    # Region and its full context support displaced SAR returns.
    region=(f*m).sum((-2,-1))/m.sum((-2,-1)).clamp_min(.01)
    factor=keep if branch==0 else 1.
    parts.extend([region*factor,f.mean((-2,-1))*factor])
  if self.use_dino:
   with torch.no_grad():
    patch=14 if self.foundation=='v2' else 16;skip=1 if self.foundation=='v2' else 5
    h,w=x.shape[-2]//patch,x.shape[-1]//patch
    if self.expected_sar:
     optical_output=self.dino(pixel_values=(x[:,:3]-self.dmean)/self.dstd,output_hidden_states=True)
     opt=optical_output.last_hidden_state[:,skip:].transpose(1,2).reshape(-1,1024,h,w).float()
    else:opt=self.dino(pixel_values=(x[:,:3]-self.dmean)/self.dstd).last_hidden_state[:,skip:].transpose(1,2).reshape(-1,1024,h,w).float()
    sar=self.sdino(pixel_values=(so-self.dmean)/self.dstd).last_hidden_state[:,skip:].transpose(1,2).reshape(-1,1024,h,w).float()
    opt=F.normalize(opt-self.center,dim=1);sar=F.normalize(sar-self.center,dim=1)
    m=F.interpolate(mask,size=(h,w),mode='area');den=m.sum((-2,-1)).clamp_min(.01)
    # Scale unit-normalized features to match the CNN feature magnitudes.
    parts.extend([(opt*m).sum((-2,-1))/den*16*keep,opt.mean((-2,-1))*16*keep,
                  (sar*m).sum((-2,-1))/den*16,sar.mean((-2,-1))*16,
                  ((sar-opt).abs()*m).sum((-2,-1))/den*16])
    if self.attentive:
     # Match the optical building to nearby SAR returns, allowing for layover.
     optical_region=(opt*m).sum((-2,-1))/den
     query=F.normalize(optical_region,dim=1)
     similarity=(sar*query[:,:,None,None]).sum(1,keepdim=True)
     proximity=.1+F.max_pool2d(m,5,1,2)
     attention=(similarity/.15+proximity.log()).flatten(2).softmax(-1).reshape_as(m)
     matched=(sar*attention).sum((-2,-1))
     parts.extend([matched*16,(matched-optical_region).abs()*16])
    if self.expected_sar:
     feature=lambda i:self.dino.norm(optical_output.hidden_states[i])[:,5:].transpose(1,2).reshape(-1,1024,h,w)
     expected=self.expected_head([None,feature(12),None,feature(24)],event)
     actual=self.expected_encoder((so-self.mean)/self.std)[3:]
     expected_parts=[]
     for prediction,target in zip(expected,actual):
      a,b=F.normalize(prediction.float(),dim=1),F.normalize(target.float(),dim=1)
      delta=(a-b).abs();cosine=1-(a*b).sum(1,keepdim=True)
      area=F.interpolate(mask,size=delta.shape[-2:],mode='area');denominator=area.sum((-2,-1)).clamp_min(.01)
      expected_parts.extend([(delta*area).sum((-2,-1))/denominator*16,delta.mean((-2,-1))*16,
                             (cosine*area).sum((-2,-1))/denominator,cosine.mean((-2,-1))])
   if self.expected_sar:parts.append(self.expected_projection(torch.cat(expected_parts,1)))
  logits=self.head(torch.cat(parts+[self.event(event),geometry],1))
  if not self.ordinal:return logits
  severity=logits.float();width=F.softplus(self.width(event).float())+.1
  intact=F.logsigmoid(-width/2-severity);destroyed=F.logsigmoid(severity-width/2)
  damaged=F.logsigmoid(width/2-severity)+F.logsigmoid(width/2+severity)+torch.log(-torch.expm1(-width))
  return torch.cat([intact,damaged,destroyed],1)
