import argparse,json,os,time,random,math
from collections import Counter
import numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from train_sam import SamData,CategorySAM,BASE,validate
from seg_model import Segmenter

class PriorSAM(CategorySAM):
 def __init__(self,base_path):
  super().__init__(False);state=torch.load(base_path,map_location='cpu',weights_only=False);self.prior=Segmenter(pretrained=False);self.prior.load_state_dict(state['model']);self.prior.eval()
  for p in self.prior.parameters():p.requires_grad_(False)
 def train(self,mode=True):
  super().train(mode)
  if hasattr(self,'prior'):self.prior.eval()
  return self
 def forward(self,x,boxes,cats):
  with torch.no_grad():
   emb=self.sam.get_image_embeddings((x-self.mean)/self.std);small=F.interpolate(x,(768,768),mode='bilinear',align_corners=False);prior=self.prior(small)[torch.arange(len(cats),device=x.device),cats][:,None].float();prior=F.interpolate(prior,(256,256),mode='bilinear',align_corners=False).clamp(-8,8)
  return self.sam(image_embeddings=emb,input_boxes=boxes[:,None],input_masks=prior,target_embedding=self.category_embedding(cats)[:,None,None,:],multimask_output=False).pred_masks[:,0,0]

def main():
 p=argparse.ArgumentParser();p.add_argument('--all-data',action='store_true');p.add_argument('--resume');p.add_argument('--base',default='artifacts/sam_full_completed_v1.pt');p.add_argument('--prior',default='artifacts/seg_768_final.pt');p.add_argument('--name',default='prior_sam_v1');p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--max-hours',type=float,default=3.5);a=p.parse_args();torch.set_num_threads(6);random.seed(823);np.random.seed(823);torch.manual_seed(823);ds=SamData(all_data=a.all_data,jitter=.25,negative_prob=.25,crop_prob=.2);val=SamData('val',False);counts=Counter(r['category'] for r in ds.rows);weights=np.array([1/math.sqrt(counts[r['category']]) for r in ds.rows]);weights=.5/len(weights)+.5*weights/weights.sum();dl=DataLoader(ds,batch_size=a.batch,sampler=WeightedRandomSampler(weights,len(ds),True),num_workers=8,pin_memory=True,persistent_workers=True);vl=DataLoader(val,batch_size=a.batch,num_workers=4,pin_memory=True)
 model=PriorSAM(BASE/a.prior).cuda();model.load_state_dict(torch.load(BASE/a.base,map_location='cpu',weights_only=False)['model'],strict=False)
 if a.resume:model.load_state_dict(torch.load(BASE/a.resume,map_location='cpu',weights_only=False)['model'],strict=False)
 opt=torch.optim.AdamW([{'params':[p for p in model.sam.parameters() if p.requires_grad],'lr':a.lr},{'params':model.category_embedding.parameters(),'lr':a.lr*5}],weight_decay=.01);start=time.time();step=0;best=0;total=len(dl)*a.epochs;losses=[];model.train()
 for ep in range(a.epochs):
  for batch in dl:
   x,boxes,cats,mask=[v.cuda(non_blocking=True) for v in batch]
   with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x,boxes,cats);out=F.interpolate(out[:,None].float(),mask.shape[-2:],mode='bilinear',align_corners=False)[:,0];prob=out.sigmoid();dice=1-(2*(prob*mask).sum((1,2))+1)/(prob.sum((1,2))+mask.sum((1,2))+1);loss=F.binary_cross_entropy_with_logits(out,mask)+dice.mean()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step();step+=1;losses.append(loss.item());mult=min(1,step/100)*(.1+.9*.5*(1+math.cos(math.pi*step/total)))
   for g,lr in zip(opt.param_groups,[a.lr,a.lr*5]):g['lr']=lr*mult
   if step%100==0 or step==1:print(json.dumps({'epoch':ep+1,'step':step,'loss':float(np.mean(losses[-100:])),'seconds':time.time()-start}),flush=True)
   if time.time()-start>a.max_hours*3600:break
  score=validate(model,vl);print('VALIDATION',ep+1,score,flush=True);state={'model':model.train_state(),'args':vars(a),'giou':score,'epoch':ep+1};dest=BASE/'artifacts'/f'{a.name}_last.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
  if score>best:best=score;dest=BASE/'artifacts'/f'{a.name}_best.pt';torch.save(state,str(dest)+'.tmp');os.replace(str(dest)+'.tmp',dest)
  if time.time()-start>a.max_hours*3600:break
if __name__=='__main__':main()
