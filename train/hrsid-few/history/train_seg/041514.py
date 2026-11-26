import os,argparse,random,json,time,math,copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from augdata import AugmentedShips
from dino_model import build_seg, compact_state

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/seg_r34.pt');p.add_argument('--iters',type=int,default=4500);p.add_argument('--size',type=int,default=512);p.add_argument('--batch',type=int,default=12);p.add_argument('--lr',type=float,default=.0005);p.add_argument('--seed',type=int,default=42);p.add_argument('--workers',type=int,default=8);p.add_argument('--save-every',type=int,default=750);p.add_argument('--arch',default='r34');p.add_argument('--resume');p.add_argument('--pseudo');p.add_argument('--labeled-prob',type=float,default=.5);p.add_argument('--cp',type=float,default=.7);p.add_argument('--holdout',default='');p.add_argument('--dice',default='global');p.add_argument('--native-prob',type=float,default=0.);p.add_argument('--balance',action='store_true');p.add_argument('--pseudo-copy',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    model=build_seg(not args.resume,args.arch).cuda()
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=False);model.load_state_dict(ck.get('model',ck),strict=False)
    ema=copy.deepcopy(model).eval()
    if args.arch=='dino':ema.dino=model.dino
    ds=AugmentedShips(args.size,args.iters*args.batch,args.cp,pseudo=args.pseudo,labeled_prob=args.labeled_prob,holdout=args.holdout.split(','),mode='seg',native_prob=args.native_prob,balance=args.balance,pseudo_copy=args.pseudo_copy)
    loader=DataLoader(ds,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=True)
    params=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('enc.')],'lr':args.lr*.3},{'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('enc.') and not n.startswith('dino.')],'lr':args.lr}]
    if args.arch=='dino_ft':params.append({'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('dino.')],'lr':args.lr*.02})
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.0001)
    start=time.time();out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);model.train();avg={}
    for step,(imgs,target) in enumerate(loader,1):
        factor=min(1.,step/100)*(.04+.96*(1+math.cos(math.pi*step/args.iters))/2)
        opt.param_groups[0]['lr']=args.lr*.3*factor;opt.param_groups[1]['lr']=args.lr*factor
        if len(opt.param_groups)>2:opt.param_groups[2]['lr']=args.lr*.02*factor
        imgs=imgs.cuda(non_blocking=True);target=target.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
        valid=target[:,2:3] if target.shape[1]>2 else torch.ones_like(target[:,:1]);target=target[:,:2]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(imgs);logits=logits.float();prob=logits.sigmoid()
            bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
            # Easy background pixels are downweighted, while foreground boundaries remain learned.
            weights=torch.where(target>.1,torch.ones_like(target)*2,.1+.9*prob.detach())
            bce=(bce*weights*valid).sum()/(valid.sum()*2).clamp(min=1)
            dims=(0,2,3) if args.dice=='global' else (2,3)
            dice=(1-(2*(prob*target*valid).sum(dims)+1)/(((prob+target)*valid).sum(dims)+1)).mean()
            loss=bce+dice
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        with torch.no_grad():
            decay=min(.995,(1+step)/(10+step))
            for ep,mp in zip(ema.parameters(),model.parameters()):
                if mp.requires_grad:ep.lerp_(mp,1-decay)
            for eb,mb in zip(ema.buffers(),model.buffers()):eb.copy_(mb)
        for k,v in [('loss',loss),('dice',dice),('bce',bce)]:avg[k]=avg.get(k,0)+v.item()/50
        if step%50==0:print(json.dumps({'step':step,'seconds':round(time.time()-start,1),'lr':round(opt.param_groups[1]['lr'],7),**{k:round(v,4) for k,v in avg.items()}}),flush=True);avg={}
        if step%args.save_every==0 or step==args.iters:
            ck={'model':compact_state(ema),'raw_model':compact_state(model),'args':vars(args),'step':step}
            torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out);torch.save(ck,out.with_name(out.stem+f'_s{step}.pt'))
    print('done',args.out,flush=True)
if __name__=='__main__':main()
