import json,re,difflib
from pathlib import Path
import numpy as np,cv2,torch
from torch.nn import functional as F
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText,Sam2Model,Sam2Processor
from peft import PeftModel
from seg_model import Segmenter
from qwen_data import messages,get_image,QWEN
BASE=Path(__file__).resolve().parent
CATEGORIES=json.load(open(BASE/'artifacts/categories.json'))
SYNONYMS=[['small car','small vehicle'],['airplane','plane'],['baseball field','baseball diamond'],['soccer ball field','football field']]
SUPERCLASSES={'airplane':['plane','a220','a321','a330','a350','boeing737','boeing747','boeing777','boeing787','arj21','c919','B1-B boomber'],'plane':['airplane','a220','a321','a330','a350','boeing737','boeing747','boeing777','boeing787','arj21','c919','B1-B boomber'],'ship':['dry cargo ship','liquid cargo ship','engineering ship','fishing boat','motorboat','passenger ship','tugboat','warship'],'vehicle':['small car','small vehicle','large vehicle','cargo truck','dump truck','bus','van','tractor','truck tractor','trailer','excavator']}
FAMILIES=[(['small car','small vehicle','large vehicle','vehicle','cargo truck','dump truck','bus','van','tractor','truck tractor','trailer','excavator'],.05),(['airplane','plane','a220','a321','a330','a350','boeing737','boeing747','boeing777','boeing787','arj21','c919','B1-B boomber'],.35),(['ship','dry cargo ship','liquid cargo ship','engineering ship','fishing boat','motorboat','passenger ship','tugboat','warship'],.2)]
ALIASES={'aircraft':'airplane','boat':'ship','tennis courts':'tennis court','soccer field':'soccer ball field','running track':'ground track field','cars':'small car'}
def parse_targets(text):
 category_order=[]
 category_match=re.search(r'"categories"\s*:\s*(\[[^\]]*\])',text)
 if category_match:
  try:category_order=json.loads(category_match.group(1))
  except Exception:pass
 try:
  start=text.index('[');end=text.rindex(']')+1;items=json.loads(text[start:end])
 except Exception:
  items=[]
  matches=list(re.finditer(r'"(?:category|label)"\s*:\s*"([^"\n]+)"',text))
  number=r'(-?\d+(?:\.\d+)?)'
  pattern=r'\[\s*'+number+r'\s*,\s*'+number+r'\s*,\s*'+number+r'\s*,\s*'+number+r'\s*\]'
  for j,match in enumerate(matches):
   fragment=text[match.end():matches[j+1].start() if j+1<len(matches) else len(text)]
   boxes=[[float(v) for v in row] for row in re.findall(pattern,fragment)]
   items.append({'category':match.group(1),'boxes':boxes})
 out=[]
 for t in items:
  if not isinstance(t,dict):continue
  cat=str(t.get('category',t.get('label','')) or '').strip()
  if cat not in CATEGORIES:
   cat=ALIASES.get(cat.lower(),cat.lower())
   if cat not in CATEGORIES:
    match=difflib.get_close_matches(cat,CATEGORIES,n=1,cutoff=.6)
    if match:cat=match[0]
  boxes=t.get('boxes',[t.get('bbox_2d',t.get('bbox',[]))]) or [];valid=[]
  if not isinstance(boxes,list):boxes=[]
  if len(boxes)==4 and isinstance(boxes[0],(int,float)):boxes=[boxes]
  for b in boxes:
   try:
    if len(b)!=4:continue
    b=[min(1000,max(0,float(v))) for v in b]
    x1,x2=sorted([b[0],b[2]]);y1,y2=sorted([b[1],b[3]])
    if x2>x1 and y2>y1:valid.append([x1,y1,x2,y2]) if [x1,y1,x2,y2] not in valid else None
   except Exception:pass
  if cat:out.append({'category':cat,'boxes':valid[:96]})
 if category_order:
  ordered=[]
  for i,cat in enumerate(category_order):
   if i<len(out):ordered.append(out[i])
   else:ordered.append({'category':str(cat),'boxes':[]})
  out=ordered
 return out[:8]
class Pipeline:
 def __init__(self,config,device='cuda:0',qwen=True,sam=True):
  self.device=device;self.cfg=config;self.processor=None;self.router=None
  if config.get('router_checkpoint'):
   import joblib
   self.router=joblib.load(BASE/config['router_checkpoint']);self.router['model'].n_jobs=1
  if qwen:
   modelpath=config.get('qwen_base',QWEN);self.processor=AutoProcessor.from_pretrained(modelpath);self.processor.tokenizer.padding_side='left'
   self.qwen=AutoModelForImageTextToText.from_pretrained(modelpath,dtype=torch.bfloat16,attn_implementation='sdpa').to(device)
   if config.get('qwen_adapter'):
    adapter_path=BASE/config['qwen_adapter'];self.qwen=PeftModel.from_pretrained(self.qwen,adapter_path)
    if (adapter_path/'vision.pt').exists():
     self.qwen.get_base_model().model.visual.float()
     self.qwen.get_base_model().model.visual.load_state_dict(torch.load(adapter_path/'vision.pt',map_location='cpu',weights_only=False))
    if not config.get('unmerged_adapter',False):self.qwen=self.qwen.merge_and_unload()
    if config.get('unmerged_adapter',False):pass
    elif config.get('preserve_rope_precision',False):
     # Positional frequency buffers stay float32, as they were during training.
     for name,parameter in self.qwen.named_parameters():
      if config.get('preserve_visual_precision',False) and name.startswith('model.visual.'):continue
      parameter.data=parameter.data.to(torch.bfloat16)
    else:self.qwen=self.qwen.to(dtype=torch.bfloat16)
   self.qwen.eval()
  self.seg=None;self.refiner=None;self.text_refiner=None;self.text_encoder=None;self.secondary_seg=None
  if config.get('seg_checkpoint'):
   state=torch.load(BASE/config['seg_checkpoint'],map_location='cpu',weights_only=False)
   self.seg=Segmenter(pretrained=False,highres=state.get('args',{}).get('highres',False),backbone=state.get('args',{}).get('backbone','dinov3')).to(device)
   self.seg.load_state_dict(state['model']);self.seg.eval()
   if config.get('refiner_checkpoint'):
    from prompt_refine import PromptRefiner
    self.refiner=PromptRefiner().to(device)
    self.refiner.load_state_dict(torch.load(BASE/config['refiner_checkpoint'],map_location='cpu',weights_only=False)['model']);self.refiner.eval()
   if config.get('text_refiner_checkpoint'):
    from text_refine import TextRefiner
    checkpoint=torch.load(BASE/config['text_refiner_checkpoint'],map_location='cpu',weights_only=False);self.text_refiner=TextRefiner().to(device);self.text_refiner.load_state_dict(checkpoint['model']);self.text_refiner.eval()
    self.text_encoder=Pipeline(checkpoint['text_config'],device,sam=False)
  if config.get('secondary_seg_checkpoint'):
   secondary_cfg={'seg_checkpoint':config['secondary_seg_checkpoint'],'seg_size':config.get('secondary_seg_size',768)}
   self.secondary_seg=Pipeline(secondary_cfg,device,qwen=False,sam=False)
  self.sam=None;self.sam_category=None;self.sam_text=None;self.sam_prior_seg=None;self.sam_explicit=None;self.query_kind=None
  if sam:
   sam_path='/opt/checkpoints/hf/sam2.1-hiera-large'
   self.samprocessor=Sam2Processor.from_pretrained(sam_path)
   self.sam=Sam2Model.from_pretrained(sam_path).to(device).eval()
   if config.get('sam_checkpoint'):
    st=torch.load(BASE/config['sam_checkpoint'],map_location='cpu',weights_only=False)['model']
    self.sam.load_state_dict({k[4:]:v for k,v in st.items() if k.startswith('sam.')},strict=False)
    self.sam_category=st['category_embedding.weight'].to(device)
    self.sam.mask_decoder.dynamic_multimask_via_stability=False
   if config.get('sam_text_checkpoint'):
    from text_sam import TextProjection
    checkpoint=torch.load(BASE/config['sam_text_checkpoint'],map_location='cpu',weights_only=False);st=checkpoint['model'];self.sam.load_state_dict({k[4:]:v for k,v in st.items() if k.startswith('sam.')},strict=False);self.sam_category=st['category_embedding.weight'].to(device);self.sam_text=TextProjection().to(device);self.sam_text.load_state_dict({k[len('text_projection.'):]:v for k,v in st.items() if k.startswith('text_projection.')});self.sam_text.eval()
    if self.text_encoder is None:self.text_encoder=Pipeline(checkpoint['text_config'],device,sam=False)
   if config.get('sam_prior_checkpoint'):
    checkpoint=torch.load(BASE/config['sam_prior_checkpoint'],map_location='cpu',weights_only=False);st=checkpoint['model'];self.sam.load_state_dict({k[4:]:v for k,v in st.items() if k.startswith('sam.')},strict=False);self.sam_category=st['category_embedding.weight'].to(device)
    prior=torch.load(BASE/checkpoint['args']['prior'],map_location='cpu',weights_only=False);self.sam_prior_size=prior.get('args',{}).get('size',768);self.sam_prior_seg=Segmenter(pretrained=False,highres=prior.get('args',{}).get('highres',False),backbone=prior.get('args',{}).get('backbone','dinov3')).to(device);self.sam_prior_seg.load_state_dict(prior['model']);self.sam_prior_seg.eval()
   if config.get('query_kind_checkpoint'):
    import joblib
    self.query_kind=joblib.load(BASE/config['query_kind_checkpoint']);alternate={key:value for key,value in config.items() if key in ['sam_checkpoint','sam_tta','sam_box_expand','sam_iterations','sam_crops','crop_max_side','crop_factor','crop_weight']};self.sam_explicit=Pipeline(alternate,device,qwen=False)
 @torch.inference_mode()
 def ground(self,images,queries):
  small=[]
  for im in images:
   im=im.copy();size=self.cfg.get('qwen_size',768)
   if self.cfg.get('qwen_upscale',False):
    w,h=im.size;scale=size/max(w,h);im=im.resize((round(w*scale),round(h*scale)),Image.Resampling.BICUBIC)
   else:im.thumbnail((size,)*2,Image.Resampling.BICUBIC)
   small.append(im)
  text=[self.processor.apply_chat_template(messages(im,q,self.cfg.get('schema','legacy')),tokenize=False,add_generation_prompt=True) for im,q in zip(small,queries)]
  inputs=self.processor(text=text,images=small,padding=True,return_tensors='pt').to(self.device)
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.cfg.get('preserve_visual_precision',False) or self.cfg.get('unmerged_adapter',False)):
   ids=self.qwen.generate(**inputs,max_new_tokens=self.cfg.get('max_new_tokens',768),do_sample=False,use_cache=True,num_beams=self.cfg.get('num_beams',1))
  texts=self.processor.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
  return [parse_targets(t) for t in texts],texts
 @torch.inference_mode()
 def semantic(self,image,targets,proposals=False):
  w,h=image.size;s=self.cfg.get('seg_size',768)
  x=torch.from_numpy(np.array(image.resize((s,s),Image.Resampling.BILINEAR))).permute(2,0,1)[None].to(self.device).float()/255
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if self.refiner is not None or self.text_refiner is not None:logits,features,stem=self.seg(x,return_features=True)
   else:logits=self.seg(x)
   if self.cfg.get('tta',False):logits=(logits+self.seg(x.flip(-1)).flip(-1))/2
  refined=None
  if self.refiner is not None:
   from prompt_refine import box_map
   cats=torch.tensor([CATEGORIES.index(t['category']) if t['category'] in CATEGORIES else 0 for t in targets],device=self.device)
   regions=torch.from_numpy(np.stack([box_map(t['boxes'],s//2) for t in targets])).to(self.device)
   with torch.autocast('cuda',dtype=torch.bfloat16):refined=self.refiner(logits,features,stem,cats,regions)
  if self.text_refiner is not None:
   from text_refine import encode_text
   from prompt_refine import box_map
   cats=torch.tensor([CATEGORIES.index(t['category']) if t['category'] in CATEGORIES else 0 for t in targets],device=self.device);emb=encode_text(self.text_encoder,[targets[0].get('_query','')]).expand(len(targets),-1)
   regions=torch.from_numpy(np.stack([box_map(t['boxes'],s//2,drop=self.cfg.get('text_drop_boxes',False)) for t in targets])).to(self.device);order=torch.tensor([t.get('_order',i) for i,t in enumerate(targets)],device=self.device)
   with torch.autocast('cuda',dtype=torch.bfloat16):refined=self.text_refiner(logits,features,stem,cats,emb,order,regions)
  out=[];proposal_masks=[]
  for target_i,t in enumerate(targets):
   if t['category'] in CATEGORIES:
    indices=[CATEGORIES.index(t['category'])]
    if self.cfg.get('merge_synonyms',False):
     for group in SYNONYMS:
      if t['category'] in group:indices.extend([CATEGORIES.index(c) for c in group])
    if self.cfg.get('merge_superclasses',False):indices.extend([CATEGORIES.index(c) for c in SUPERCLASSES.get(t['category'],[])])
    logit=logits[:,sorted(set(indices))].float().amax(dim=1,keepdim=True)
    if refined is not None:logit=refined[target_i:target_i+1].float()
    p=F.interpolate(logit,size=(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid().cpu().numpy()
    if self.cfg.get('merge_families',False) and t['boxes']:
     from mask_router import region_mask
     area=max((b[2]-b[0])*(b[3]-b[1])/1e6 for b in t['boxes'])
     for family,limit in FAMILIES:
      if t['category'] in family and area<limit:
       fl=logits[:,[CATEGORIES.index(c) for c in family]].float().amax(1,keepdim=True)
       fp=F.interpolate(fl,size=(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid().cpu().numpy()
       p=np.maximum(p,fp*region_mask(t,h,w,.25))
   else:p=np.zeros((h,w),np.float32)
   out.append(p)
   if proposals:
    prop=p
    for family,_ in ([] if self.cfg.get('class_only_proposals',False) else FAMILIES):
     if t['category'] in family:
      fl=logits[:,[CATEGORIES.index(c) for c in family]].float().amax(1,keepdim=True)
      prop=F.interpolate(fl,size=(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid().cpu().numpy();break
    proposal_masks.append(prop)
  if self.secondary_seg is not None:
   from crop_model import FINE_CATEGORIES
   allowed=self.cfg.get('secondary_seg_categories',FINE_CATEGORIES);selected=[i for i,t in enumerate(targets) if t['category'] in allowed]
   if selected:
    secondary=self.secondary_seg.semantic(image,[targets[i] for i in selected]);weight=self.cfg.get('secondary_seg_weight',.5)
    for i,p in zip(selected,secondary):
     if self.cfg.get('secondary_seg_proposals_only',False):
      if proposals:proposal_masks[i]=np.maximum(proposal_masks[i],p)
     else:out[i]=(1-weight)*out[i]+weight*p
  return (out,proposal_masks) if proposals else out
 @torch.inference_mode()
 def sam_masks(self,image,targets):
  if self.query_kind is not None and targets:
   implicit=float(self.query_kind.predict_proba([targets[0].get('_query','')])[0,list(self.query_kind[-1].classes_).index(True)])
   if implicit<=self.cfg.get('query_kind_threshold',.5):return self.sam_explicit.sam_masks(image,targets)
  text_embedding=None
  if self.sam_text is not None and targets:
   from text_refine import encode_text
   with torch.autocast('cuda',dtype=torch.bfloat16):text_embedding=self.sam_text(encode_text(self.text_encoder,[targets[0].get('_query','')]))
  result=self._sam_masks_once(image,targets,text_embedding)
  transforms=self.cfg.get('sam_tta',[])
  if self.sam_text is not None:
   orientation=bool(re.search(r'\b(left\w*|right\w*|top\w*|bottom\w*|upper\w*|lower\w*|north\w*|south\w*|east\w*|west\w*|above|below|horizontal|vertical|clock)\b',targets[0].get('_query',''),re.I)) if targets else False
   if not self.cfg.get('sam_text_tta',False) or orientation:transforms=[]
  for kind in transforms:
   im=image
   for operation in kind:
    if operation=='h':im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif operation=='v':im=im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    elif operation=='t':im=im.transpose(Image.Transpose.TRANSPOSE)
    else:raise ValueError('Unknown SAM augmentation: '+kind)
   changed=[]
   for target in targets:
    boxes=[]
    for x1,y1,x2,y2 in target['boxes']:
     for operation in kind:
      if operation=='h':x1,x2=1000-x2,1000-x1
      elif operation=='v':y1,y2=1000-y2,1000-y1
      else:x1,y1,x2,y2=y1,x1,y2,x2
     boxes.append([x1,y1,x2,y2])
    changed.append({**target,'boxes':boxes})
   augmented=self._sam_masks_once(im,changed,text_embedding)
   for i,mask in enumerate(augmented):
    for operation in reversed(kind):
     if operation=='h':mask=mask[:,::-1]
     elif operation=='v':mask=mask[::-1,:]
     else:mask=mask.T
    result[i]+=mask
  if transforms:result=[m/(1+len(transforms)) for m in result]
  return result
 @torch.inference_mode()
 def _sam_masks_once(self,image,targets,text_embedding=None):
  w,h=image.size;boxes=[];groups=[]
  for i,t in enumerate(targets):
   for b in t['boxes']:
    x1,y1,x2,y2=b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000
    expand=self.cfg.get('sam_box_expand',0);mx=max(1,(x2-x1))*expand;my=max(1,(y2-y1))*expand
    boxes.append([max(0,x1-mx),max(0,y1-my),min(w,x2+mx),min(h,y2+my)]);groups.append(i)
  result=[np.zeros((h,w),np.float32) for _ in targets]
  if not boxes:return result
  emb=None;prior_logits=None
  # Bound decoder memory when a query refers to many instances.
  for off in range(0,len(boxes),32):
   inputs=self.samprocessor(images=image,input_boxes=[boxes[off:off+32]],return_tensors='pt').to(self.device)
   extra={}
   if self.sam_category is not None:
    catids=[CATEGORIES.index(targets[groups[j]]['category']) if targets[groups[j]]['category'] in CATEGORIES else 0 for j in range(off,min(off+32,len(boxes)))]
    extra['target_embedding']=self.sam_category[catids][None,:,None,:]
    if text_embedding is not None:extra['target_embedding']=extra['target_embedding']+text_embedding[None,:,None,:]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if self.sam_prior_seg is not None:
     if emb is None:emb=self.sam.get_image_embeddings(inputs['pixel_values'])
     if prior_logits is None:
      mean=torch.tensor([.485,.456,.406],device=self.device)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=self.device)[None,:,None,None];rgb=inputs['pixel_values']*std+mean;prior_logits=self.sam_prior_seg(F.interpolate(rgb,(self.sam_prior_size,self.sam_prior_size),mode='bilinear',align_corners=False)).float()
     n=len(catids);repeated=[e.expand(n,-1,-1,-1) for e in emb];prior=F.interpolate(prior_logits[0,catids][:,None],(256,256),mode='bilinear',align_corners=False).clamp(-8,8);extra_prior={'target_embedding':extra['target_embedding'].transpose(0,1)}
     outputs=self.sam(image_embeddings=repeated,input_boxes=inputs['input_boxes'][0,:,None],input_masks=prior,multimask_output=False,**extra_prior)
    elif emb is None:
     outputs=self.sam(**inputs,multimask_output=False,**extra);emb=outputs.image_embeddings
    else:outputs=self.sam(image_embeddings=emb,input_boxes=inputs['input_boxes'],multimask_output=False,**extra)
   lowres=outputs.pred_masks[:,0,0] if self.sam_prior_seg is not None else outputs.pred_masks[0,:,0]
   iterations=self.cfg.get('sam_prior_iterations',self.cfg.get('sam_iterations',1)) if self.sam_prior_seg is not None else self.cfg.get('sam_iterations',1)
   for _ in range(iterations-1):
    n=lowres.shape[0];repeated=[e.expand(n,-1,-1,-1) for e in emb];extra2={}
    if 'target_embedding' in extra:extra2['target_embedding']=extra['target_embedding'].transpose(0,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
     mask_input=lowres[:,None]
     if self.cfg.get('sam_iteration_clamp'):mask_input=mask_input.clamp(-self.cfg['sam_iteration_clamp'],self.cfg['sam_iteration_clamp'])
     refined=self.sam(image_embeddings=repeated,input_boxes=inputs['input_boxes'][0,:,None],input_masks=mask_input,multimask_output=False,**extra2)
    lowres=refined.pred_masks[:,0,0]
   masks=F.interpolate(lowres[:,None].float(),(h,w),mode='bilinear',align_corners=False)[:,0].sigmoid().cpu().numpy()
   for j,m in enumerate(masks):result[groups[off+j]]=np.maximum(result[groups[off+j]],m)
  if self.cfg.get('sam_crops',False):
   tasks=[]
   for i,t in enumerate(targets):
    if t['category'] not in set(FAMILIES[0][0]+FAMILIES[1][0]+FAMILIES[2][0]):continue
    if len(t['boxes'])>24:continue
    for b in t['boxes']:
     x1,y1,x2,y2=b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000
     span=max(x2-x1,y2-y1)
     if span>self.cfg.get('crop_max_side',96):continue
     side=max(64,span*self.cfg.get('crop_factor',4));cx=(x1+x2)/2;cy=(y1+y2)/2
     left=max(0,int(cx-side/2));top=max(0,int(cy-side/2));right=min(w,int(cx+side/2+1));bottom=min(h,int(cy+side/2+1))
     crop=image.crop((left,top,right,bottom));box=[x1-left,y1-top,x2-left,y2-top]
     tasks.append((i,crop,box,(left,top,right,bottom)))
   crops=[np.zeros((h,w),np.float32) for _ in targets];coverage=[np.zeros((h,w),bool) for _ in targets]
   for off in range(0,len(tasks),8):
    batch=tasks[off:off+8];inputs=self.samprocessor(images=[r[1] for r in batch],input_boxes=[[r[2]] for r in batch],return_tensors='pt').to(self.device);extra={}
    if self.sam_category is not None:
     cats=[CATEGORIES.index(targets[r[0]]['category']) for r in batch];extra['target_embedding']=self.sam_category[cats][:,None,None,:]
     if text_embedding is not None:extra['target_embedding']=extra['target_embedding']+text_embedding[:,None,None,:]
    with torch.autocast('cuda',dtype=torch.bfloat16):outputs=self.sam(**inputs,multimask_output=False,**extra)
    for j,(i,crop,box,rect) in enumerate(batch):
     left,top,right,bottom=rect;pred=F.interpolate(outputs.pred_masks[j,0,0][None,None].float(),(bottom-top,right-left),mode='bilinear',align_corners=False)[0,0].sigmoid().cpu().numpy()
     crops[i][top:bottom,left:right]=np.maximum(crops[i][top:bottom,left:right],pred)
     coverage[i][top:bottom,left:right]=True
   for i in range(len(targets)):
    if coverage[i].any():
     weight=self.cfg.get('crop_weight',.5);region=coverage[i];result[i][region]=(1-weight)*result[i][region]+weight*crops[i][region]
  return result
 def combine(self,sem,sam,targets):
  out=[]
  for idx,t in enumerate(targets):
   p=sem[idx];h,w=p.shape
   if self.router is not None and sam is not None:
    from mask_router import features,candidate_mask
    values=self.router['model'].predict(features(p,sam[idx],t,CATEGORIES,context=self.router.get('context',False))[None])[0]
    choice=int(values.argmax()) if values.max()>=self.router['margin'] else 3
    out.append(candidate_mask(p,sam[idx],t,choice,self.router.get('candidates')).astype(np.uint8));continue
   weight=self.cfg.get('sam_weight',0.0)
   weight=self.cfg.get('category_sam_weights',{}).get(t['category'],weight)
   if t['category'] not in CATEGORIES:weight=1.0
   if not t['boxes']:weight=0.0
   if self.cfg.get('dense_fallback',False) and len(t['boxes'])>=24 and t['category'] in set(FAMILIES[0][0]+FAMILIES[2][0]):weight=min(weight,.25)
   if sam is not None and self.cfg.get('sam_empty_fallback',False) and sam[idx].max()<.5:weight=0.0
   if sam is not None and weight>0:p=(1-weight)*p+weight*sam[idx]
   mask=p>self.cfg.get('threshold',.5)
   margin=self.cfg.get('box_margin',-1)
   if margin>=0 and t['boxes']:
    region=np.zeros_like(mask)
    for b in t['boxes']:
     x1,y1,x2,y2=b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000
     mx=max(5,(x2-x1)*margin);my=max(5,(y2-y1)*margin)
     region[max(0,int(y1-my)):min(h,int(y2+my+1)),max(0,int(x1-mx)):min(w,int(x2+mx+1))]=True
    mask&=region
   out.append(mask.astype(np.uint8))
  return out
