import torch
from torch import nn
from torch.nn import functional as F
from seg_model import Conv,Residual

def prompt(query):return 'Locate the objects or regions referred to by this aerial-image query:\n'+query+'\n'

@torch.inference_mode()
def encode_text(pipe,queries):
 processor=pipe.processor;processor.tokenizer.padding_side='right';inputs=processor.tokenizer([prompt(q) for q in queries],padding=True,return_tensors='pt',truncation=True,max_length=384).to(pipe.device)
 with torch.autocast('cuda',dtype=torch.bfloat16):hidden=pipe.qwen.model.language_model(**inputs,use_cache=False).last_hidden_state
 mask=inputs['attention_mask'];last=hidden[torch.arange(len(queries),device=hidden.device),mask.sum(1)-1];mean=(hidden.float()*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
 processor.tokenizer.padding_side='left'
 return torch.cat([last.float(),mean],1)

class TextRefiner(nn.Module):
 def __init__(self):
  super().__init__();self.text=nn.Sequential(nn.LayerNorm(5120),nn.Linear(5120,256),nn.GELU(),nn.Linear(256,64));self.category=nn.Embedding(122,32);self.order=nn.Embedding(8,16)
  self.trunk=nn.Sequential(Conv(128+64+32+16+1+2+2,128),Residual(128),Residual(128));self.fine=nn.Sequential(Conv(128+64+1+2,64),Residual(64),nn.Conv2d(64,1,1));nn.init.zeros_(self.fine[-1].weight);nn.init.zeros_(self.fine[-1].bias)
 def forward(self,logits,features,stem,cats,embedding,order,regions,bi=None):
  if bi is None:bi=torch.zeros(len(cats),device=cats.device,dtype=torch.long)
  feat=features[bi];logit=logits[bi,cats][:,None];st=stem[bi];n,_,h,w=feat.shape;cat=self.category(cats);text=self.text(embedding);order=self.order(order.clamp(0,7));condition=torch.cat([cat,text,order],1)[:,:,None,None].expand(-1,-1,h,w)
  yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=feat.device),torch.linspace(-1,1,w,device=feat.device),indexing='ij');xy=torch.stack([xx,yy])[None].expand(n,-1,-1,-1);reg=F.interpolate(regions,(h,w),mode='bilinear',align_corners=False);base=F.interpolate(logit,(h,w),mode='bilinear',align_corners=False)
  y=self.trunk(torch.cat([feat,condition,base,reg,xy],1));y=F.interpolate(y,st.shape[-2:],mode='bilinear',align_corners=False);base=F.interpolate(logit,st.shape[-2:],mode='bilinear',align_corners=False);reg=F.interpolate(regions,st.shape[-2:],mode='bilinear',align_corners=False)
  return base+self.fine(torch.cat([y,st,base,reg],1))
