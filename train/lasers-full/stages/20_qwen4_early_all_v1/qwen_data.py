import json,random,re,copy
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
PROMPT=('Identify the objects or regions requested by the text in this aerial image. '
        'Return only a JSON array, one entry per requested category, in the order requested. '
        'Each entry has "category" (the precise category name) and "boxes" (all target bounding boxes). '
        'Box coordinates are integers [x1,y1,x2,y2] normalized to 0..1000. '
        'When there are more than 24 instances, give one box enclosing all of them.\nText: ')
BASE=Path(__file__).resolve().parent
QWEN='/opt/checkpoints/hf/Qwen3-VL-4B-Instruct'
PROMPT_CATEGORIES_FIRST=('Identify the objects or regions requested by the text in this aerial image. Return only JSON with two fields. First, \"categories\": the precise category names in the order requested. Second, \"targets\": an array in the same order, each with \"category\" and \"boxes\" containing all target bounding boxes. Coordinates are integers [x1,y1,x2,y2] normalized to 0..1000. When there are more than 24 instances, give one box enclosing all of them.\nText: ')
PROMPT_CONDITIONAL=('Locate only the requested target category in this aerial image, respecting every spatial and descriptive restriction in the original query. Return a JSON array with one entry containing "category" and "boxes" for all matching instances. Box coordinates are integers [x1,y1,x2,y2] normalized to 0..1000. When there are more than 24 instances, give one box enclosing all of them.\n')
def messages(image,query,schema='legacy'):
 return [{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':(PROMPT_CATEGORIES_FIRST if schema=='categories_first' else PROMPT_CONDITIONAL if schema=='conditional' else PROMPT)+query}]}]
def get_image(path,size=768,upscale=False):
 image=Image.open(path).convert('RGB')
 if upscale:
  w,h=image.size;scale=size/max(w,h);return image.resize((round(w*scale),round(h*scale)),Image.Resampling.BICUBIC)
 image.thumbnail((size,size),Image.Resampling.BICUBIC);return image

def target(row,schema='legacy',sort_boxes=False):
 h,w=row['size'];out=[]
 for t in row['targets']:
  boxes=t['boxes']
  if len(boxes)>24: boxes=[[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]]
  if sort_boxes:boxes=sorted(boxes,key=lambda b:((b[0]+b[2])/2,(b[1]+b[3])/2))
  boxes=[[max(0,min(1000,round(v*1000/(w if i%2==0 else h)))) for i,v in enumerate(b)] for b in boxes]
  out.append({'category':t['category'],'boxes':boxes})
 if schema=='categories_first':out={'categories':[t['category'] for t in out],'targets':out}
 return json.dumps(out,separators=(',',':'))
class QwenData(Dataset):
 def __init__(self,processor,split='train',size=768,all_data=False,upscale=False,schema='legacy',sort_boxes=False,augment=False):
  self.rows=[r for r in json.load(open(BASE/'artifacts/query_records.json')) if all_data or r['split']==split];self.processor=processor;self.size=size;self.upscale=upscale;self.schema=schema;self.sort_boxes=sort_boxes;self.augment=augment
  if schema=='conditional':
   expanded=[]
   for r in self.rows:
    for t in r['targets']:expanded.append({**r,'query':'Original query: '+r['query']+'\nTarget category: '+t['category'],'targets':[t]})
   self.rows=expanded
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  row=self.rows[i];image=get_image('/app/data/train/images/'+row['image'],self.size,self.upscale)
  if self.augment and random.random()<.5 and not re.search(r'\b(left\w*|right\w*|top\w*|bottom\w*|upper\w*|lower\w*|north\w*|south\w*|east\w*|west\w*|above|below|clockwise|counterclockwise|horizontal|vertical|clock|highest|lowest|uppermost|lowermost)\b',row['query'],re.I):
   row=copy.deepcopy(row);h,w=row['size']
   if random.random()<.5:
    image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    for t in row['targets']:t['boxes']=[[w-b[2],b[1],w-b[0],b[3]] for b in t['boxes']]
   if random.random()<.5:
    image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for t in row['targets']:t['boxes']=[[b[0],h-b[3],b[2],h-b[1]] for b in t['boxes']]
   if random.random()<.5:
    image=image.transpose(Image.Transpose.TRANSPOSE);row['size']=[w,h]
    for t in row['targets']:t['boxes']=[[b[1],b[0],b[3],b[2]] for b in t['boxes']]
  p=self.processor;msgs=messages(image,row['query'],self.schema)
  prompt=p.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
  answer=target(row,self.schema,self.sort_boxes)+p.tokenizer.eos_token
  full=prompt+answer
  enc=p(text=[full],images=[image],return_tensors='pt')
  prompt_ids=p.tokenizer(prompt,add_special_tokens=False)['input_ids']
  # The tokenizer counts one image marker; the processor expands it into visual tokens.
  answer_ids=p.tokenizer(answer,add_special_tokens=False)['input_ids']
  labels=enc['input_ids'].clone();labels[:,:-len(answer_ids)]=-100
  enc['labels']=labels
  return enc
class QwenCollator:
 def __init__(self,p):self.p=p
 def __call__(self,batch):
  maxlen=max(x['input_ids'].shape[1] for x in batch);out={}
  for key in ['input_ids','attention_mask','labels','mm_token_type_ids']:
   if key not in batch[0]:continue
   pad=self.p.tokenizer.pad_token_id if key=='input_ids' else (-100 if key=='labels' else 0)
   out[key]=torch.cat([torch.nn.functional.pad(x[key],(0,maxlen-x[key].shape[1]),value=pad) for x in batch])
  for key in ['pixel_values','image_grid_thw']:out[key]=torch.cat([x[key] for x in batch])
  return out
