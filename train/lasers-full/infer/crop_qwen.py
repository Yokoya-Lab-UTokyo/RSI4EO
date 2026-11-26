"""LoRA-adapted Qwen visual crop classifier."""
from pathlib import Path
import torch
from torch import nn
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import get_peft_model,LoraConfig,PeftModel
BASE_MODEL='/opt/checkpoints/hf/Qwen3-VL-2B-Instruct'
class QwenCrop(nn.Module):
 def __init__(self,adapter=None,tune_vision=False):
  super().__init__();base=AutoModelForImageTextToText.from_pretrained(BASE_MODEL,dtype=torch.bfloat16,attn_implementation='sdpa');base.config.use_cache=False
  self.model=PeftModel.from_pretrained(base,adapter,is_trainable=tune_vision) if adapter else get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','qkv','proj'],task_type='CAUSAL_LM'))
  self.model.enable_input_require_grads();self.head=nn.Sequential(nn.LayerNorm(base.config.text_config.hidden_size),nn.Linear(base.config.text_config.hidden_size,29));self.tune_vision=tune_vision
  if tune_vision or (adapter and (Path(adapter)/'vision.pt').exists()):
   self.model.get_base_model().model.visual.float()
   if adapter:self.model.get_base_model().model.visual.load_state_dict(torch.load(Path(adapter)/'vision.pt',map_location='cpu',weights_only=False))
  if tune_vision:
   for p in self.model.get_base_model().model.visual.parameters():p.requires_grad_(True)
  if adapter:self.head.load_state_dict(torch.load(Path(adapter)/'head.pt',map_location='cpu',weights_only=False))
 def forward(self,inputs):
  hidden=self.model.get_base_model().model(**inputs,use_cache=False).last_hidden_state
  last=hidden[torch.arange(len(hidden),device=hidden.device),inputs['attention_mask'].sum(1)-1]
  return self.head(last.float())
 def save(self,path,args):
  import json
  path=Path(path);self.model.save_pretrained(path);torch.save(self.head.state_dict(),path/'head.pt')
  if self.tune_vision:torch.save(self.model.get_base_model().model.visual.state_dict(),path/'vision.pt')
  json.dump(vars(args),open(path/'training_args.json','w'))
class CropCollator:
 def __init__(self):
  self.processor=AutoProcessor.from_pretrained(BASE_MODEL);self.processor.tokenizer.padding_side='right'
  self.prompt=self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':'Identify the object in this aerial image crop.'}]}],tokenize=False,add_generation_prompt=True)
 def __call__(self,batch):
  from PIL import Image
  images=[Image.fromarray((x.permute(1,2,0).numpy()*255).clip(0,255).astype('uint8')) for x,_ in batch]
  inputs=self.processor(text=[self.prompt]*len(images),images=images,padding=True,return_tensors='pt')
  return inputs,torch.tensor([y for _,y in batch])
