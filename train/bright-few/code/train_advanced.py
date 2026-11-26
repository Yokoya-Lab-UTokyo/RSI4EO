import argparse, json, time, random, os, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from advanced_model import AdvancedNet,small_state_dict
from advanced_data import LabeledCrops

def loss_fn(out,y,damage_weight=0.,sample_weights=None):
    logits,aux,bld=out
    w=torch.tensor([.6,1.,1.35,1.],device=y.device)
    if sample_weights is None:ce=F.cross_entropy(logits.float(),y,weight=w)
    else:
        pw=sample_weights.gather(1,y.flatten(1)).reshape_as(y)*w[y]
        ce=(F.cross_entropy(logits.float(),y,reduction='none')*pw).sum()/pw.sum().clamp_min(1)
    p=logits.float().softmax(1)
    one=F.one_hot(y,4).permute(0,3,1,2).float()
    inter=(p*one).sum((0,2,3)); den=(p+one).sum((0,2,3))
    dice=(1-(2*inter+1)/(den+1)).mean()
    ya=F.interpolate(y[:,None].float(),size=aux.shape[-2:],mode='nearest')[:,0].long()
    if sample_weights is None:al=F.cross_entropy(aux.float(),ya,weight=w)
    else:
        aw=sample_weights.gather(1,ya.flatten(1)).reshape_as(ya)*w[ya]
        al=(F.cross_entropy(aux.float(),ya,reduction='none')*aw).sum()/aw.sum().clamp_min(1)
    bl=F.binary_cross_entropy_with_logits(bld[:,0].float(),(ya>0).float())
    if damage_weight:
        yd=(y-1).clamp_min(0)
        dl=F.cross_entropy(logits[:,1:].float(),yd,reduction='none')
        dl=(dl*(y>0)).sum()/(y>0).sum().clamp_min(1)
    else:dl=0.
    return ce+.65*dice+.2*al+.15*bl+damage_weight*dl

@torch.no_grad()
def validate(model,ds,holdout=True):
    model.eval()
    cm=torch.zeros(4,4,device='cuda',dtype=torch.float64)
    for (x,y),ev in zip(ds.samples,ds.events):
        # Full image gives the same image context at inference.
        xt=torch.from_numpy(x.transpose(2,0,1).copy()).cuda().float()[None]/255
        yt=torch.from_numpy(y.astype(np.int64)).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(xt,torch.tensor([ev],device='cuda')).argmax(1)[0]
        if holdout: pred,yt=pred[:,800:],yt[:,800:]
        cm+=torch.bincount((yt*4+pred).flatten(),minlength=16).reshape(4,4)
    iou=cm.diag()/(cm.sum(0)+cm.sum(1)-cm.diag()).clamp_min(1)
    model.train()
    return iou.cpu().tolist()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='weights/advanced.pt');p.add_argument('--iters',type=int,default=2000)
    p.add_argument('--batch',type=int,default=12);p.add_argument('--crop',type=int,default=384)
    p.add_argument('--tune-dino',type=int,default=0);p.add_argument('--no-dino',action='store_true')
    p.add_argument('--event-dim',type=int,default=16);p.add_argument('--holdout',action='store_true')
    p.add_argument('--sar-dino',action='store_true')
    p.add_argument('--factorized',action='store_true');p.add_argument('--damage-sar-only',action='store_true')
    p.add_argument('--damage-weight',type=float,default=0.)
    p.add_argument('--freeze-cnn',action='store_true');p.add_argument('--dropout',type=float,default=0.)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--aligned',action='store_true')
    p.add_argument('--freeze-sar',action='store_true')
    p.add_argument('--adapted-sar',action='store_true');p.add_argument('--dino-difference',action='store_true')
    p.add_argument('--sar-dino-pretrained',default='')
    p.add_argument('--damage-mix',type=float,default=0.)
    p.add_argument('--linear-damage',action='store_true')
    p.add_argument('--decoder-bn',action='store_true')
    p.add_argument('--tune-sar-dino',type=int,default=0)
    p.add_argument('--seed',type=int,default=13);p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--encoder-lr',type=float,default=.00004);p.add_argument('--dino-lr',type=float,default=.000004)
    p.add_argument('--val-every',type=int,default=250);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume',default='')
    p.add_argument('--sar-pretrained',default='')
    args=p.parse_args()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    cfg=dict(tune_dino=args.tune_dino,use_dino=not args.no_dino,event_dim=args.event_dim,sar_dino=args.sar_dino,
             factorized=args.factorized,damage_sar_only=args.damage_sar_only,freeze_cnn=args.freeze_cnn,dropout=args.dropout,aligned=args.aligned,freeze_sar=args.freeze_sar,
             adapted_sar=args.adapted_sar,dino_difference=args.dino_difference,linear_damage=args.linear_damage,decoder_bn=args.decoder_bn,tune_sar_dino=args.tune_sar_dino)
    model=AdvancedNet(**cfg).cuda()
    if args.resume:
        model.load_state_dict(torch.load(args.resume,map_location='cpu',weights_only=False)['model'],strict=False)
    if args.sar_pretrained:
        pre=torch.load(args.sar_pretrained,map_location='cpu',weights_only=False)
        model.sar.load_state_dict(pre['sar'])
        if args.aligned:model.align_head.load_state_dict(pre['head'])
    if args.sar_dino_pretrained:
        pre=torch.load(args.sar_dino_pretrained,map_location='cpu',weights_only=False)
        model.sdino.load_state_dict(pre['model'])
        if args.dino_difference:model.feature_center.copy_(pre['center'].reshape(1,1024,1,1))
    ds=LabeledCrops(crop=args.crop,length=args.iters*args.batch,holdout=args.holdout,seed=args.seed,damage_mix=args.damage_mix)
    loader=DataLoader(ds,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    groups=[{'params':[v for k,v in model.named_parameters() if v.requires_grad and not k.startswith(('dino.','sdino.','opt.','sar.'))],'lr':args.lr},
            {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('opt.','sar.'))],'lr':args.encoder_lr},
            {'params':[v for k,v in model.named_parameters() if v.requires_grad and k.startswith(('dino.','sdino.'))],'lr':args.dino_lr}]
    opt=torch.optim.AdamW(groups,weight_decay=args.weight_decay)
    lrs=[g['lr'] for g in groups]
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    t=time.time();best=-1
    model.train()
    for step,(x,y,ev) in enumerate(loader,1):
        x,y,ev=x.cuda(non_blocking=True),y.cuda(non_blocking=True),ev.cuda(non_blocking=True)
        fac=min(step/60,1.)*(.08+.92*(1-step/args.iters)**.9)
        for g,lr in zip(opt.param_groups,lrs):g['lr']=lr*fac
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=loss_fn(model(x,ev,auxiliary=True),y,args.damage_weight)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if step%50==0:
            print(json.dumps({'step':step,'loss':round(loss.item(),4),'seconds':round(time.time()-t,1)}),flush=True)
        if step%args.val_every==0 or step==args.iters:
            iou=validate(model,ds,args.holdout)
            score=float(np.mean(iou))
            print(json.dumps({'step':step,'iou':iou,'miou':score,'holdout':args.holdout}),flush=True)
            state={'model':small_state_dict(model),'config':cfg,'args':vars(args),'step':step,'iou':iou}
            torch.save(state,str(out)+'.tmp');os.replace(str(out)+'.tmp',out)
            if score>best:
                best=score;torch.save(state,out.with_name(out.stem+'_best.pt'))
    print('complete',str(out),time.time()-t,flush=True)

if __name__=='__main__':main()
