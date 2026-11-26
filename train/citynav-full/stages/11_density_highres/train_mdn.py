import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import json
import re
import math
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText,AutoProcessor
from peft import PeftModel
from train_vlm import CropDataset
from vlm_data import VLM_PATH
from mdn import PointDensity,loss_density,predict_point,log_density

PREFIX='{"point":['
class Collator:
    def __init__(self,p):self.p=p
    def __call__(self,items):
        texts=[];images=[];points=[];visible=[];sides=[]
        for image,prompt,answer in items:
            m=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
            texts.append(self.p.apply_chat_template(m,tokenize=False,add_generation_prompt=True)+PREFIX)
            images.append(image);a=json.loads(answer);points.append(np.array(a['point'])/1000);visible.append(a['visible']);sides.append(float(re.search(r'covers (\d+) metres',prompt)[1]))
        x=self.p(text=texts,images=images,return_tensors='pt',padding=True)
        return x,torch.tensor(np.array(points),dtype=torch.float32),torch.tensor(visible,dtype=torch.float32),sides

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=12);p.add_argument('--resume',default='artifacts/vlm4_disjoint_epoch1');p.add_argument('--all',action='store_true');p.add_argument('--name',default='mdn4_disjoint');p.add_argument('--head-lr',type=float,default=.0005);p.add_argument('--encoder-lr',type=float,default=.000008);p.add_argument('--image-size',type=int,default=640);p.add_argument('--extra');p.add_argument('--epoch-offset',type=int,default=0);p.add_argument('--flight-data');p.add_argument('--freeze-vision',action='store_true');p.add_argument('--coverage',type=float,default=0.);p.add_argument('--steps',type=int,default=0);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(133);np.random.seed(133)
    config=json.load(open(a.resume+'/nav_config.json')) if os.path.isfile(a.resume+'/nav_config.json') else {}
    model_path=config.get('model',VLM_PATH);overlay=config.get('overlay',False);rich=config.get('rich',False)
    proc=AutoProcessor.from_pretrained(model_path);proc.tokenizer.padding_side='left'
    whole=AutoModelForImageTextToText.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa')
    if os.path.isfile(a.resume+'/vision.pt'):whole.model.visual.load_state_dict(torch.load(a.resume+'/vision.pt',map_location='cpu',weights_only=True))
    if os.path.isfile(a.resume+'/text.pt'):whole.model.language_model.load_state_dict(torch.load(a.resume+'/text.pt',map_location='cpu',weights_only=True),strict=False)
    model=PeftModel.from_pretrained(whole,a.resume,is_trainable=True).cuda();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
    if a.freeze_vision:
        for name,param in model.named_parameters():
            if '.visual.' in name:param.requires_grad_(False)
    encoder=model.get_base_model().model;hidden=model.config.text_config.hidden_size;head=PointDensity(hidden=hidden).cuda()
    if os.path.isfile(a.resume+'/head.pt'):head.load_state_dict(torch.load(a.resume+'/head.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW([{'params':head.parameters(),'lr':a.head_lr},{'params':[p for p in model.parameters() if p.requires_grad],'lr':a.encoder_lr}],weight_decay=.01)
    train=CropDataset(all_scenes=a.all,image_size=a.image_size,extra=a.extra,overlay=overlay,rich=rich);val=CropDataset(validation=True,image_size=a.image_size,overlay=overlay,rich=rich)
    if a.flight_data:
        from train_vlm import MixedFlightDataset
        train=MixedFlightDataset(train,a.flight_data,all_scenes=a.all)
    trainloader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=4,collate_fn=Collator(proc));valloader=DataLoader(val,batch_size=a.batch,num_workers=2,collate_fn=Collator(proc))
    def forward(x):
        x={k:v.cuda(non_blocking=True) for k,v in x.items()}
        h=encoder(**x,use_cache=False).last_hidden_state
        return head(h[:,-1])
    angle=torch.arange(48,device='cuda')*2.399963229728653
    radius=((torch.arange(48,device='cuda')+.5)/48).sqrt()
    disk=torch.stack((angle.cos()*radius,angle.sin()*radius),-1)
    def training_loss(params,target,visible,sides):
        loss=loss_density(params,target,visible)
        if a.coverage:
            scales=20/torch.tensor(sides,device='cuda')
            points=target[:,None]+disk[None]*scales[:,None,None]
            logmass=log_density(params,points).logsumexp(-1)-math.log(48)+torch.log(torch.pi*scales.square())
            loss=(1-a.coverage)*loss-a.coverage*logmass.clamp(max=0).mean()
        return loss
    start=time.time();best=0;step=0
    for epoch in range(a.epochs):
        train.epoch=epoch+a.epoch_offset;model.train();head.train();losses=[]
        for x,target,vis,sides in trainloader:
            opt.zero_grad(set_to_none=True);params=forward(x);loss=training_loss(params,target.cuda(),vis.cuda(),sides);loss.backward();torch.nn.utils.clip_grad_norm_(list(head.parameters())+[p for p in model.parameters() if p.requires_grad],2.);opt.step();losses.append(loss.item());step+=1
            if step%50==0:print(json.dumps(dict(epoch=epoch,step=step,loss=np.mean(losses[-50:]),elapsed=time.time()-start)),flush=True)
            if a.steps and step>=a.steps:break
        model.eval();head.eval();errors=[];vls=[]
        with torch.inference_mode():
            for x,target,vis,sides in valloader:
                params=forward(x);point,pvis=predict_point(params,sides);errors.extend((torch.linalg.vector_norm(point.cpu()-target,dim=-1)*torch.tensor(sides)).tolist());vls.append(loss_density(params,target.cuda(),vis.cuda()).item())
        sr=float(np.mean(np.array(errors)<=20));print(json.dumps(dict(epoch=epoch,sr=sr,ne=np.mean(errors),validation_loss=np.mean(vls))),flush=True)
        if sr>best or a.all:
            best=max(best,sr);directory='artifacts/'+a.name;model.save_pretrained(directory);os.chmod(directory+'/adapter_model.safetensors',0o644);torch.save(head.cpu().state_dict(),directory+'/head.pt');head.cuda()
            json.dump(dict(model=model_path,overlay=overlay,rich=rich,mode='mdn',prefix=PREFIX,image_size=a.image_size,head_hidden=hidden),open(directory+'/nav_config.json','w'))
            import shutil
            if os.path.isfile(a.resume+'/vision.pt'):shutil.copy2(a.resume+'/vision.pt',directory+'/vision.pt')
            if os.path.isfile(a.resume+'/text.pt'):shutil.copy2(a.resume+'/text.pt',directory+'/text.pt')
            shutil.copytree(directory,directory+'_epoch'+str(epoch),dirs_exist_ok=True)
        if a.steps and step>=a.steps:break

if __name__=='__main__':main()
