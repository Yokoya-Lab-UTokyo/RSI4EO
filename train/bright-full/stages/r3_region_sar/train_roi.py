"""Train an object damage classifier from the supplied training regions only."""
import os,time,json,math,copy,argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler,Subset
import vrank
from roi_model import RegionClassifier
from roi_data import ObjectCrops,ProposalCrops

@torch.no_grad()
def evaluate(model,loader,device,world):
    classes=model.config.get('num_classes',3)
    model.eval();cm=torch.zeros(classes,classes,device=device,dtype=torch.float64)
    for x,m,e,g,c,y,area in loader:
        x=x.to(device,non_blocking=True);m=m.to(device,non_blocking=True);e=e.to(device);g=g.to(device);c=c.to(device);y=y.to(device);area=area.to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x,m,e,g,c).argmax(1)
        cm+=(y.double()*area[:,None]).T@F.one_hot(p,classes).double()
    if world>1:dist.all_reduce(cm)
    d=cm.diag();iou=d/(cm.sum(0)+cm.sum(1)-d).clamp_min(1)
    return iou.cpu().tolist(),cm.cpu().tolist()

def save(model,path,args,step,score):
    tmp=str(path)+'.tmp';torch.save({'model':model.state_dict(),'config':model.config,'step':step,'args':vars(args),'score':score},tmp);os.replace(tmp,path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='roi_a');ap.add_argument('--steps',type=int,default=7000);ap.add_argument('--batch',type=int,default=16);ap.add_argument('--workers',type=int,default=5);ap.add_argument('--size',type=int,default=256);ap.add_argument('--lr',type=float,default=.0005);ap.add_argument('--seed',type=int,default=43);ap.add_argument('--train-dino',type=int,default=6);ap.add_argument('--all-data',action='store_true');ap.add_argument('--resume');ap.add_argument('--val-every',type=int,default=1000);ap.add_argument('--max-seconds',type=int,default=13200)
    ap.add_argument('--area-power',type=float,default=.5);ap.add_argument('--max-area-weight',type=float,default=4.);ap.add_argument('--dice-weight',type=float,default=0.)
    ap.add_argument('--proposals');ap.add_argument('--mix-ground-truth',type=float,default=.35)
    ap.add_argument('--sar-detail',action='store_true')
    ap.add_argument('--sar-transformer',action='store_true')
    args=ap.parse_args()
    rank=int(os.getenv('RANK','0'));local=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'));device=torch.device('cuda',local)
    torch.set_num_threads(3);torch.cuda.set_device(local);torch.manual_seed(args.seed+rank);vrank.configure_determinism()
    if world>1:dist.init_process_group('nccl',device_id=device)
    checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True) if args.resume else None
    configuration=dict(checkpoint['config']) if checkpoint else {}
    configuration['train_dino']=args.train_dino
    if args.proposals:configuration['num_classes']=4
    if args.sar_detail:configuration['sar_detail']=True
    if args.sar_transformer:configuration['sar_transformer']=True
    raw=RegionClassifier(**configuration,pretrained=not bool(args.resume)).to(device)
    if checkpoint:
        state=checkpoint['model']
        if args.proposals and state['head.7.weight'].shape[0]==3:
            weight=torch.zeros_like(raw.head[-1].weight,device='cpu');bias=torch.full_like(raw.head[-1].bias,-3.,device='cpu')
            weight[1:]=state['head.7.weight'];bias[1:]=state['head.7.bias']
            state=dict(state);state['head.7.weight']=weight;state['head.7.bias']=bias
        report=raw.load_state_dict(state,strict=not args.sar_detail)
        if args.sar_detail:
            allowed={'sar_detail_project.weight','sar_detail_project.bias'}
            if set(report.missing_keys)-allowed or report.unexpected_keys:raise ValueError(report)
        del checkpoint
    ema=copy.deepcopy(raw).eval()
    for p in ema.parameters():p.requires_grad=False
    params={}
    for n,p in raw.named_parameters():
        if not p.requires_grad:continue
        mult=.04 if n.startswith(('opt.','sar_transformer.')) else .3 if n.startswith('sar.') else 1.
        decay=.01 if p.ndim>1 else 0.
        params.setdefault((mult,decay),[]).append(p)
    opt=torch.optim.AdamW([{'params':p,'lr':args.lr*mul,'scale':mul,'weight_decay':decay} for (mul,decay),p in params.items()],fused=True)
    model=DDP(raw,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True) if world>1 else raw
    dataset=ProposalCrops if args.proposals else ObjectCrops
    data_args=dict(proposal_dir=args.proposals,mix_ground_truth=args.mix_ground_truth) if args.proposals else {}
    train=dataset(train=True,all_data=args.all_data,length=args.steps*args.batch*vrank.WORLD,size=args.size,seed=args.seed*100000,**data_args)
    loader=DataLoader(train,batch_sampler=vrank.RankBatchSampler(len(train),args.batch,vrank.WORLD),**vrank.loader_kwargs())
    valdata=dataset(train=False,size=args.size,**data_args);val=DataLoader(Subset(valdata,range(rank,len(valdata),world)),batch_size=32,num_workers=3,pin_memory=True)
    ep=dict(ema.named_parameters());mp=dict(raw.named_parameters());keys=[n for n,p in mp.items() if p.requires_grad];es=[ep[n] for n in keys];ms=[mp[n] for n in keys]
    path=Path('weights');path.mkdir(exist_ok=True);log=Path('logs')/(args.out+'.jsonl');start=time.time();best=-1;model.train()
    if rank==0:print(json.dumps({'start':vars(args),'train_objects':len(train.objects),'val_objects':len(valdata.objects)}),flush=True)
    ranks=vrank.Ranks(raw,args.seed,device)
    for step,batches in enumerate(vrank.grouped(loader),1):
        rate=min(1.,step/150)*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
        for group in opt.param_groups:group['lr']=args.lr*group['scale']*rate
        opt.zero_grad(set_to_none=True)
        def compute(x,m,e,g,c,y,area):
            x=x.to(device,non_blocking=True);m=m.to(device,non_blocking=True);e=e.to(device,non_blocking=True);g=g.to(device,non_blocking=True);c=c.to(device,non_blocking=True);y=y.to(device,non_blocking=True);area=area.to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x,m,e,g,c).float();weight=(area.float()/1000).pow(args.area_power).clamp(.5,args.max_area_weight)
                numerator=(-(y*logits.log_softmax(1)).sum(1)*weight).sum()
                loss=numerator/weight.sum()
                if args.dice_weight:
                    p=logits.softmax(1);pixel_weight=(area.float()/1000).clamp(.05,150)[:,None]
                    inter=(p*y*pixel_weight).sum(0);den=((p+y)*pixel_weight).sum(0)
                    statistics=torch.cat([torch.stack([numerator,weight.sum()]),inter,den])
                    statistics,=vrank.global_sums(statistics)
                    if world>1:
                        from torch.distributed.nn.functional import all_reduce
                        statistics=all_reduce(statistics,op=dist.ReduceOp.SUM)
                    classes=logits.shape[1];inter,den=statistics[2:2+classes],statistics[2+classes:]
                    loss=statistics[0]/statistics[1]+args.dice_weight*(1-(2*inter+.01)/(den+.01)).mean()
            return loss
        loss=ranks.step(batches,compute,two_pass=bool(getattr(args,'dice_weight',0)))
        torch.nn.utils.clip_grad_norm_(raw.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(.997,(1+step)/(10+step));torch._foreach_lerp_(es,ms,1-decay)
            for eb,mb in zip(ema.buffers(),raw.buffers()):eb.copy_(mb)
        if step%25==0 or step==1:
            if rank==0:
                entry={'step':step,'loss':float(loss),'elapsed':round(time.time()-start,1)};print(json.dumps(entry),flush=True)
                with open(log,'a') as f:f.write(json.dumps(entry)+'\n')
        if step%args.val_every==0 or step==args.steps:
            iou,cm=evaluate(ema,val,device,world);score=sum(iou)/len(iou)
            if rank==0:
                entry={'step':step,'object_miou':score,'iou':iou,'confusion':cm,'split':'training_probe' if args.all_data else 'holdout','elapsed':round(time.time()-start,1)};print(json.dumps(entry),flush=True)
                with open(log,'a') as f:f.write(json.dumps(entry)+'\n')
                save(ema,path/(args.out+'_last.pt'),args,step,score)
                if score>best:best=score;save(ema,path/(args.out+'_best.pt'),args,step,score)
            model.train()
        elif step%500==0 and rank==0:save(ema,path/(args.out+'_last.pt'),args,step,None)
        if vrank.after_step(step,path,args.out):break
        if step%25==0:
            flag=torch.tensor(int(vrank.time_up(start,args.max_seconds)),device=device)
            if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            if flag.item():
                if rank==0:save(ema,path/(args.out+'_last.pt'),args,step,None)
                break
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
