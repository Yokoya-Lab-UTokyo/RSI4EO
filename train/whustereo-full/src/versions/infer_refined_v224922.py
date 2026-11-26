"""Inference for the learned stereo fusion/refinement pipeline."""
import time
from pathlib import Path
import numpy as np,tifffile,torch
from infer import read,load_model,predict
from calibration import load_calibration,dino_stats,pair_stats
from dino_features import DinoFeatures
from refinement_model import FusionRefiner
from stereo import warp

@torch.inference_mode()
def worker(rank,world,args,config,ids):
    torch.set_num_threads(4);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    models=[load_model(s,device) for s in config['models']];calibrators=[]
    for spec in config['models']:
        calibrators.append(load_calibration(spec['calibration'],device) if spec.get('calibration') else None)
    encoder=DinoFeatures().to(device).eval()
    if config.get('cache_features',False):
        for model in models:
            if model.__class__.__name__ in ('StereoDino','StereoAlignedDino'):model.dino_encoder=encoder
    head_specs=config.get('refiners',[{'weights':config.get('refiner'),'flips':config.get('refine_flips',False),'decision':config.get('decision','d1')}])
    heads=[]
    for spec in head_specs:
        ck=torch.load(spec['weights'],map_location='cpu',weights_only=False)
        if ck.get('kind')=='neighborhood':
            from refinement_neighborhood import NeighborhoodRefiner
            refine=NeighborhoodRefiner(**ck['config']).to(device).eval()
        elif ck.get('kind')=='warp':
            from refinement_warp import WarpRefiner
            refine=WarpRefiner(**ck['config']).to(device).eval()
        elif ck.get('kind')=='distribution':
            from refinement_distribution import DistributionRefiner
            refine=DistributionRefiner(**ck['config']).to(device).eval();refine.decision='probability' if spec.get('probability_average',False) else spec.get('decision','d1')
        else:refine=FusionRefiner(**ck['config']).to(device).eval()
        refine.load_state_dict(ck['model']);heads.append(refine)
    needs_uncertainty=any(h.config.get('confidence',False) for h in heads)
    needs_matching=any(h.config.get('matching',False) for h in heads)
    needs_sgm=any(h.config.get('sgm',False) for h in heads)
    needs_dual_dino=any(h.config.get('semantic_channels',2048)==4096 for h in heads);second_encoder=None
    probability_ensemble=config.get('probability_ensemble',False)
    if probability_ensemble:
        signatures=[(s.get('teacher_indices'),s.get('teacher_groups'),h.radius) for s,h in zip(head_specs,heads)]
        if not all(s.get('probability_average',False) for s in head_specs) or any(s!=signatures[0] for s in signatures):raise ValueError('Probability fusion requires matching residual bins and teacher inputs')
    root=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);started=time.time()
    for k,name in enumerate(ids[rank::world]):
        l=read(root/'left'/f'{name}.tif').to(device);r=read(root/'right'/f'{name}.tif').to(device)
        lr=tifffile.imread(root/'left'/f'{name}.tif').astype(np.float32);rr=tifffile.imread(root/'right'/f'{name}.tif').astype(np.float32)
        df=encoder(l).to(torch.float16);ds=dino_stats(df[0].float().cpu().numpy());raw=[];corrected=[];uncertainties=[]
        feature_cache={('dinov3',1.,False,False):(df,None)} if config.get('cache_features',False) else None
        for model,cal,spec in zip(models,calibrators,config['models']):
            views=[predict(model,l,r,s,f,spec.get('hflip',False),feature_cache,spec.get('native_dino_scale',False)) for s in spec.get('scales',[1.]) for f in ([False,True] if spec.get('vflip',False) else [False])]
            stack=torch.stack(views);p=stack.mean(0)
            if needs_uncertainty:uncertainties.append(stack.std(0,unbiased=False))
            del stack
            raw.append(p)
            if cal is not None:
                vec=np.concatenate([ds,pair_stats(p[0,0].cpu().numpy(),lr,rr)])
                bias=cal(torch.from_numpy(vec)[None].to(device)).reshape(1,1,1,1)
                p=p+bias
            corrected.append(p)
        for index,spec in enumerate(config['models']):
            if 'align_to' in spec:
                delta=(corrected[spec['align_to']]-corrected[index]).flatten(1).median(1).values.reshape(-1,1,1,1)
                corrected[index]=corrected[index]+delta
        preds=torch.cat(corrected,1);physical=raw[config.get('physical_index',1)];wr=warp(r,physical)
        if needs_dual_dino:
            second_features=feature_cache.get(('dinov2',1.,False,False),(None,None))[0] if feature_cache is not None else None
            if second_features is None:
                if second_encoder is None:
                    from dinov2_features import DinoV2Features
                    second_encoder=DinoV2Features().to(device).eval()
                second_features=second_encoder(l).to(torch.float16)
            dual_features=torch.cat([df,second_features],1)
        confidence_maps=torch.cat(uncertainties,1) if needs_uncertainty else None
        if needs_matching:
            from photometric import matching_costs
            matching_maps=torch.from_numpy(matching_costs(l[0,0].cpu().numpy(),r[0,0].cpu().numpy(),physical[0,0].cpu().numpy()))[None].to(device)
        if needs_sgm:
            from classical_evidence import classical_disparity,auxiliary_features
            auxiliary_maps=torch.from_numpy(auxiliary_features(classical_disparity(l[0,0].cpu().numpy(),r[0,0].cpu().numpy()),physical[0,0].cpu().numpy()))[None].to(device)
        head_values=[];head_weights=[];head_probabilities=[]
        for refine,spec in zip(heads,head_specs):
            if spec.get('teacher_groups'):
                selected=torch.cat([preds[:,group].mean(1,keepdim=True) for group in spec['teacher_groups']],1)
                if refine.config.get('confidence',False):selected_confidence=torch.cat([confidence_maps[:,group].mean(1,keepdim=True) for group in spec['teacher_groups']],1)
            else:selected=preds[:,spec.get('teacher_indices',list(range(preds.shape[1])))]
            if refine.config.get('confidence',False) and not spec.get('teacher_groups'):selected_confidence=confidence_maps[:,spec.get('teacher_indices',list(range(preds.shape[1])))]
            values=[];flips=[(),(-2,),(-1,),(-2,-1)] if spec.get('flips',False) else [()]
            inputs=[l,wr,physical,selected,dual_features if refine.config.get('semantic_channels',2048)==4096 else df]
            if refine.config.get('confidence',False):inputs.append(selected_confidence)
            if refine.config.get('matching',False):inputs.append(matching_maps)
            if refine.config.get('sgm',False):inputs.append(auxiliary_maps)
            for dims in flips:
                tensors=[t.flip(dims) if dims else t for t in inputs]
                with torch.autocast('cuda',dtype=torch.bfloat16):p=refine(*tensors)
                values.append(p.flip(dims) if dims else p)
            value=torch.stack(values).mean(0);blend=spec.get('blend',config.get('refine_blend',1.))
            temperature=spec.get('residual_temperature',1.)
            if temperature!=1.:
                if not spec.get('probability_average',False) or temperature<=0:raise ValueError('Residual temperature requires positive-temperature probability inference')
                value=value.clamp_min(1e-12).pow(1./temperature);value=value/value.sum(1,keepdim=True)
            if probability_ensemble:head_probabilities.append(value)
            if spec.get('probability_average',False):
                from refinement_distribution import distribution_decision
                value=selected.float().mean(1,keepdim=True)+distribution_decision(value,refine.radius)
            value=blend*value+(1-blend)*selected.mean(1,keepdim=True)
            head_values.append(value);head_weights.append(spec.get('weight',1.))
        pred=sum(v*w for v,w in zip(head_values,head_weights))/sum(head_weights)
        if probability_ensemble:
            probability=sum(v*w for v,w in zip(head_probabilities,head_weights))/sum(head_weights)
            pred=selected.float().mean(1,keepdim=True)+distribution_decision(probability,heads[0].radius)
        p=pred[0,0].float().cpu().numpy().astype(np.float32)
        if config.get('median_filter',0):
            import cv2
            p=cv2.medianBlur(p,config['median_filter'])
        if config.get('bilateral'):
            import cv2
            cv2.setNumThreads(1);p=cv2.bilateralFilter(p,*config['bilateral'])
        if config.get('output_clip'):p=np.clip(p,*config['output_clip'])
        if not np.isfinite(p).all():raise RuntimeError('Non-finite prediction')
        tifffile.imwrite(out/f'{name}.tif',p)
        if k%10==0:print(f'GPU {rank}: {k+1}/{len(ids[rank::world])} pairs, {time.time()-started:.1f}s',flush=True)
    print(f'GPU {rank}: finished {len(ids[rank::world])} pairs in {time.time()-started:.1f}s',flush=True)
