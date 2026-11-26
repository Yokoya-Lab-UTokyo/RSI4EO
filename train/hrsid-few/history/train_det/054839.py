import os, argparse, random, json, time, math, copy
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from augdata import AugmentedShips,collate
from det_model import build_detector

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/det_r50.pt');p.add_argument('--iters',type=int,default=6000);p.add_argument('--size',type=int,default=640);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=.003);p.add_argument('--seed',type=int,default=12);p.add_argument('--workers',type=int,default=8);p.add_argument('--save-every',type=int,default=1000);p.add_argument('--arch',default='r50');p.add_argument('--resume');p.add_argument('--pseudo');p.add_argument('--labeled-prob',type=float,default=.5);p.add_argument('--cp',type=float,default=.65);p.add_argument('--holdout',default='');p.add_argument('--optimizer',default='sgd');p.add_argument('--native-prob',type=float,default=0.);p.add_argument('--balance',action='store_true');p.add_argument('--pseudo-copy',action='store_true');p.add_argument('--scale-min',type=float,default=.65);p.add_argument('--scale-max',type=float,default=1.6);p.add_argument('--border-mode',default='reflect');args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    if args.arch in ('dino','dino_ft','dino_full','dino2_ft','dino2_full'):
        from det_dino import build_dino_detector
        model=build_dino_detector(not args.resume,args.size,('full' if args.arch.endswith('_full') else args.arch.endswith('_ft')),2 if args.arch.startswith('dino2') else 3).cuda()
    else:model=build_detector(not args.resume,args.size,args.arch).cuda()
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=False);state=ck.get('model',ck)
        if args.arch.startswith('dino') and any(k.startswith('backbone.body.') for k in state):
            state={('backbone.local.'+k[len('backbone.'):] if k.startswith('backbone.') else k):v for k,v in state.items()}
        if args.arch=='r50_p1' and ck.get('args',{}).get('arch')!='r50_p1':
            shifted={}
            for key,value in state.items():
                if key.startswith(('backbone.fpn.inner_blocks.','backbone.fpn.layer_blocks.')):
                    parts=key.split('.');parts[3]=str(int(parts[3])+1);key='.'.join(parts)
                shifted[key]=value
            state=shifted
        if args.arch=='r101' and ck.get('args',{}).get('arch')!='r101':
            state={k:v for k,v in state.items() if not k.startswith('backbone.body.')}
            from torchvision.models import resnet101
            body=resnet101(weights=None)
            body.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet101-cd907fc2.pth',map_location='cpu',weights_only=True))
            model.backbone.body.load_state_dict({k:v for k,v in body.state_dict().items() if not k.startswith('fc.')},strict=False)
        model.load_state_dict(state,strict=False)
    from ignore_regions import enable_ignore_regions
    enable_ignore_regions(model)
    ds=AugmentedShips(args.size,args.iters*args.batch,args.cp,pseudo=args.pseudo,labeled_prob=args.labeled_prob,holdout=args.holdout.split(','),native_prob=args.native_prob,balance=args.balance,pseudo_copy=args.pseudo_copy,scale=(args.scale_min,args.scale_max),border_mode=args.border_mode)
    loader=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,collate_fn=collate,pin_memory=True,persistent_workers=True)
    params=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and (n.startswith('backbone.body') or n.startswith('backbone.local.body'))],'lr':args.lr*.3}, {'params':[p for n,p in model.named_parameters() if p.requires_grad and not (n.startswith('backbone.body') or n.startswith('backbone.local.body')) and not n.startswith('backbone.dino.')],'lr':args.lr}]
    if args.arch in ('dino_ft','dino_full','dino2_ft','dino2_full'):params.append({'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.dino.')],'lr':args.lr*.02})
    if args.optimizer=='adamw':opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.0001)
    else:opt=torch.optim.SGD(params,lr=args.lr,momentum=.9,weight_decay=.0001)
    start=time.time();out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);model.train();avg={}
    for step,(imgs,targets) in enumerate(loader,1):
        factor=min(1.,step/200.)*(.1+.9*(1+math.cos(math.pi*step/args.iters))/2)
        opt.param_groups[0]['lr']=args.lr*.3*factor;opt.param_groups[1]['lr']=args.lr*factor
        if len(opt.param_groups)>2:opt.param_groups[2]['lr']=args.lr*.02*factor
        imgs=[x.cuda(non_blocking=True) for x in imgs];targets=[{k:v.cuda(non_blocking=True) for k,v in t.items()} for t in targets]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):losses=model(imgs,targets);loss=sum(losses.values())
        if not torch.isfinite(loss):print('nonfinite',step,flush=True);continue
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
        for k,v in losses.items():avg[k]=avg.get(k,0)+v.item()/50
        if step%50==0:
            print(json.dumps({'step':step,'seconds':round(time.time()-start,1),'lr':round(opt.param_groups[1]['lr'],7),**{k:round(v,4) for k,v in avg.items()}}),flush=True);avg={}
        if step%args.save_every==0 or step==args.iters:
            trainable={k for k,p in model.named_parameters() if p.requires_grad}
            ck={'model':{k:v for k,v in model.state_dict().items() if not k.startswith('backbone.dino.') or k in trainable},'args':vars(args),'step':step}
            torch.save(ck,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
            torch.save(ck,out.with_name(out.stem+f'_s{step}.pt'))
    print('done',args.out,flush=True)
if __name__=='__main__':main()
