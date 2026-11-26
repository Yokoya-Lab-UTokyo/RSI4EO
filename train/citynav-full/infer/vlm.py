import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import json
import re
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText,AutoProcessor,LogitsProcessor,LogitsProcessorList
from peft import PeftModel
from vlm_data import VLM_PATH

class PointMassProcessor(LogitsProcessor):
    """Choose a coordinate by nearby probability mass in the trained numeric head."""
    def __init__(self,tokenizer,start,prompts,radius,device):
        self.tok=tokenizer;self.start=start
        tokens=[tokenizer.encode(str(i),add_special_tokens=False) for i in range(1000)]
        self.numbers=[i for i,t in enumerate(tokens) if len(t)==1]
        if len(self.numbers)!=1000:
            raise ValueError('Coordinate-mass decoding requires single-token integers; this tokenizer uses separate digits.')
        self.ids=torch.tensor([tokens[i][0] for i in self.numbers],device=device)
        self.numbers=torch.tensor(self.numbers,device=device)
        self.radii=[int(round(radius/float(re.search(r'covers (\d+) metres',p)[1])*1000)) for p in prompts]
    def __call__(self,input_ids,scores):
        generated=self.tok.batch_decode(input_ids[:,self.start:],skip_special_tokens=True)
        for i,text in enumerate(generated):
            if not re.search(r'"point"\s*:\s*\[\s*(?:-?\d+\s*,\s*)?$',text):continue
            row=scores[i,self.ids]
            if scores[i].argmax()!=self.ids[row.argmax()]:continue
            p=torch.zeros(1000,device=scores.device);p[self.numbers]=row.softmax(-1)
            r=max(1,self.radii[i]);mass=F.avg_pool1d(p[None,None],2*r+1,stride=1,padding=r)[0,0]
            preferred=mass[self.numbers].argmax();token=self.ids[preferred]
            maximum=scores[i].max();scores[i,token]=maximum+2
        return scores

def parse_prediction(text):
    try:
        match=re.search(r'\{.*?\}',text,re.S)
        d=json.loads(match[0] if match else text)
        point=np.array(d['point'],dtype=float)
        if point.shape==(2,) and np.isfinite(point).all():return point,bool(d.get('visible',False))
    except (ValueError,KeyError,TypeError):pass
    match=re.search(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',text)
    if match:return np.array([float(match[1]),float(match[2])]),'true' in text.lower()
    return np.array([500.,500.]),False

class VLM:
    def __init__(self,adapter=None,path=VLM_PATH,device='cuda',number_radius=0.,beams=1):
        self.device=device
        self.number_radius=number_radius
        self.beams=beams
        self.overlay=False;self.rich=False;self.dual=False;self.boxes=False;self.mixed_base=False;self.near=False
        self.mode='text';self.prefix=''
        self.head_building=None
        if adapter and os.path.isfile(adapter+'/nav_config.json'):
            config=json.load(open(adapter+'/nav_config.json'));path=config['model'];self.overlay=config.get('overlay',False)
            self.mode=config.get('mode','text');self.prefix=config.get('prefix','')
            self.rich=config.get('rich',False)
            self.dual=config.get('dual',False)
            self.boxes=config.get('boxes',False)
            self.mixed_base=config.get('mixed_base',False)
            self.near=config.get('near',False)
        model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa')
        if self.mixed_base:
            if config.get('full_vision'):model.model.visual.float()
            if config.get('full_text_layers'):
                for layer in model.model.language_model.layers[-config['full_text_layers']:]:layer.float()
                model.model.language_model.norm.float()
        if adapter and os.path.isfile(adapter+'/vision.pt'):
            model.model.visual.load_state_dict(torch.load(adapter+'/vision.pt',map_location='cpu',weights_only=True))
        if adapter and os.path.isfile(adapter+'/text.pt'):
            loaded=model.model.language_model.load_state_dict(torch.load(adapter+'/text.pt',map_location='cpu',weights_only=True),strict=False)
            if loaded.unexpected_keys:raise ValueError('Unexpected trained text parameters: '+str(loaded.unexpected_keys[:5]))
        if adapter:model=PeftModel.from_pretrained(model,adapter).merge_and_unload()
        self.model=model.to(device).eval()
        if self.mode=='patch':
            from patch_localizer import PatchLocalizer
            self.head=PatchLocalizer(hidden=config.get('head_hidden',2560)).to(device).eval();self.head.load_state_dict(torch.load(adapter+'/head.pt',map_location='cpu',weights_only=True))
        if self.mode=='mdn':
            from mdn import PointDensity
            self.head=PointDensity(hidden=config.get('head_hidden',2560)).to(device).eval();self.head.load_state_dict(torch.load(adapter+'/head.pt',map_location='cpu',weights_only=True))
        self.processor=AutoProcessor.from_pretrained(path);self.processor.tokenizer.padding_side='left'
    @torch.inference_mode()
    def near_probability(self,images,prompts,bs=12):
        if not self.near:raise ValueError('The stopping adapter must be trained with near-target supervision.')
        from vlm_data import near_prompt
        true=self.processor.tokenizer.encode('true',add_special_tokens=False)[0]
        false=self.processor.tokenizer.encode('false',add_special_tokens=False)[0]
        out=[]
        for i in range(0,len(images),bs):
            texts=[self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':near_prompt(p)}]}],tokenize=False,add_generation_prompt=True)+'{"near":' for p in prompts[i:i+bs]]
            x=self.processor(text=texts,images=images[i:i+bs],return_tensors='pt',padding=True).to(self.device)
            logits=self.model(**x,use_cache=False,logits_to_keep=1).logits[:,-1]
            out.extend(torch.sigmoid(logits[:,true].float()-logits[:,false].float()).cpu().tolist())
        return out
    def load_building_head(self,path):
        if self.mode!='mdn':raise ValueError('Alternative density heads require the density localizer.')
        from mdn import PointDensity
        hidden=self.model.config.text_config.hidden_size
        self.head_building=PointDensity(hidden=hidden).to(self.device).eval()
        self.head_building.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    @torch.inference_mode()
    def __call__(self,images,prompts,bs=16):
        if self.boxes:
            from vlm_data import box_prompt
            prompts=[box_prompt(p) for p in prompts]
        if self.near:
            from vlm_data import near_prompt
            prompts=[near_prompt(p) for p in prompts]
        if self.beams>1:bs=min(bs,4)
        result=[];density_batches=[];patch_batches=[];self.last_density=None;self.last_patch=None;self.last_near=[]
        for i in range(0,len(images),bs):
            sample_images=[im if isinstance(im,list) else [im] for im in images[i:i+bs]]
            texts=[self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'} for _ in ims]+[{'type':'text','text':p}]}],tokenize=False,add_generation_prompt=True)+self.prefix for p,ims in zip(prompts[i:i+bs],sample_images)]
            x=self.processor(text=texts,images=[im for ims in sample_images for im in ims],return_tensors='pt',padding=True).to(self.device)
            if self.mode=='patch':
                from patch_localizer import patch_point
                h=self.model.model(**x,use_cache=False).last_hidden_state
                logits,params=self.head(h,x['input_ids'],x['image_grid_thw'],self.model.config.image_token_id)
                patch_batches.append(logits);density_batches.append(params)
                sides=[float(re.search(r'covers (\d+) metres',p)[1]) for p in prompts[i:i+bs]]
                points,vis=patch_point(logits,params,sides)
                result.extend([(p*1000,bool(v>.5)) for p,v in zip(points.cpu().numpy(),vis.cpu().numpy())])
                continue
            if self.mode=='mdn':
                from mdn import predict_point
                h=self.model.model(**x,use_cache=False).last_hidden_state[:,-1]
                params=self.head(h);sides=[float(re.search(r'covers (\d+) metres',p)[1]) for p in prompts[i:i+bs]]
                if self.head_building is not None:
                    chosen=[]
                    for prompt in prompts[i:i+bs]:
                        target=re.search(r'Target: ([^\n]*)',prompt)
                        chosen.append(bool(target and re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',target[1],re.I) and not re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',target[1],re.I)))
                    choose=torch.tensor(chosen,device=self.device)
                    alternate=self.head_building(h)
                    params=tuple(torch.where(choose.reshape(-1,*([1]*(p.ndim-1))),q,p) for p,q in zip(params,alternate))
                density_batches.append(params)
                points,vis=predict_point(params,sides)
                result.extend([(p*1000,bool(v>.5)) for p,v in zip(points.cpu().numpy(),vis.cpu().numpy())])
                continue
            kw={}
            if self.number_radius>0:
                processor=PointMassProcessor(self.processor.tokenizer,x['input_ids'].shape[1],prompts[i:i+bs],self.number_radius,self.device)
                kw['logits_processor']=LogitsProcessorList([processor])
            if self.beams>1:
                y=self.model.generate(**x,max_new_tokens=40,do_sample=False,num_beams=self.beams,num_return_sequences=self.beams,return_dict_in_generate=True,output_scores=True,**kw)
                outputs=self.processor.batch_decode(y.sequences[:,x['input_ids'].shape[1]:],skip_special_tokens=True)
                scores=y.sequences_scores.float().reshape(-1,self.beams).cpu().numpy()
                for j,row in enumerate(scores):
                    parsed=[parse_prediction(o) for o in outputs[j*self.beams:(j+1)*self.beams]]
                    points=np.stack([p for p,v in parsed]);visible=np.array([v for p,v in parsed]);weight=np.exp((row-row.max())*16);weight/=weight.sum()
                    side=float(re.search(r'covers (\d+) metres',prompts[i+j])[1]);distance=np.linalg.norm(points[:,None]-points[None],axis=-1)*side/1000
                    mass=(np.exp(-.5*(distance/15)**2)*weight[None]).sum(1);k=mass.argmax()
                    local=np.exp(-.5*(distance[k]/20)**2)*weight;local/=local.sum()
                    point=(points*local[:,None]).sum(0);v=bool((visible*local).sum()>.5)
                    result.append((point,v))
                continue
            if self.near:kw.update(return_dict_in_generate=True,output_scores=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.mixed_base):
                y=self.model.generate(**x,max_new_tokens=96 if self.boxes else 64 if self.near else 48,do_sample=False,**kw)
            if self.near:
                true=self.processor.tokenizer.encode('true',add_special_tokens=False)[0];false=self.processor.tokenizer.encode('false',add_special_tokens=False)[0]
                tokens=y.sequences[:,x['input_ids'].shape[1]:]
                for j,row in enumerate(tokens):
                    where=((row==true)|(row==false)).nonzero().flatten()
                    k=int(where[0]) if len(where) else -1
                    self.last_near.append(float(torch.sigmoid(y.scores[k][j,true]-y.scores[k][j,false])) if k>=0 else 0.)
                y=y.sequences
            outputs=self.processor.batch_decode(y[:,x['input_ids'].shape[1]:],skip_special_tokens=True)
            result.extend([parse_prediction(o) for o in outputs])
        if density_batches:self.last_density=tuple(torch.cat([p[k] for p in density_batches]) for k in range(5))
        if patch_batches:self.last_patch=torch.cat(patch_batches)
        return result
