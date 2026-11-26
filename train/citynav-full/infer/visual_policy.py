"""Closed-loop inference with per-episode visual and detection memory."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import time
import json
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
sys.path.insert(0,'/opt/citynav')
from citynav.geometry import view_area_corners,Pose
from common import spatial_features,language_prompt,pixel_world,grid_world
from model import SpatialPrior,VisualRefiner,best_pixel
from encode_text import TextEncoder
from encode_vision import VisionEncoder
from policy import load_prior

def north_image(rgb,pose,ground,size=736,side=144.):
    c=view_area_corners(Pose(*pose),ground)
    dst=np.stack(((c[:,0]-pose[0])/side*size+size/2,(pose[1]-c[:,1])/side*size+size/2),-1).astype(np.float32)
    src=np.array([[0,0],[rgb.shape[1]-1,0],[rgb.shape[1]-1,rgb.shape[0]-1],[0,rgb.shape[0]-1]],np.float32)
    return cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(src,dst),(size,size))

@torch.inference_mode()
def run(env,prior_path='artifacts/prior.pt',visual_path='artifacts/visual.pt',vision_every=2,no_vision=False,vlm_adapter=None,vlm_strength=1.,average_vision=False,stop_radius=5.,early_stop=0.,vlm_side=160.,vlm_pixels=640,invisible_penalty=0.,budget_aware=False,max_queries=3,query_interval=3,adaptive_query=False,temporal_weight=0.,collect_dir=None,vlm_adapter2=None,ensemble_weight=.5,steering=False,rgb_size=512,view_jitter=False,approach_radius=30.,collect_decisions=None,stopper_path=None,stopper_threshold=.05,mdn_density=False,fusion_path=None,building_side=0.,bound_mask=False,ensemble_density=False,start_context=False,mass_tie=0.,requery_unseen=False,mass_stop=0.,near_stop=0.,route_vehicles=False,coarse_prior2=None,decode_scale=1,reflect_view=False,stop_vlm_path=None,stop_prob=.98,building_head=None,vehicle_strength=1.,collect_stops=None,stop_all_views=False,density_pixels=0,stop_pixels=0,sparse_routing=False,coarse_radius=0.,rescore_near=False,near_weight=2.,rescore_nonvehicle=False,density_ensemble=None,density_building_head=None,density_buildings_only=False):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    info=env.info();scenes=info['scenes'];textenc=TextEncoder();visenc=None if no_vision else VisionEncoder();priornet=load_prior(prior_path)
    second_prior=load_prior(coarse_prior2) if coarse_prior2 else None
    checkpoint=torch.load(visual_path,map_location='cpu',weights_only=False)
    grid_size=int(checkpoint.get('grid',80));pixel_radius=3.5*grid_size/80
    extra_channels=int(checkpoint.get('extra_channels',0))
    if checkpoint.get('arch')=='unet':
        from unet_refiner import UNetRefiner
        refiner_type=UNetRefiner
    else:refiner_type=VisualRefiner
    refiner=refiner_type(dilations=checkpoint.get('dilations',(1,2,4)),extra_channels=extra_channels).cuda().eval();refiner.load_state_dict(checkpoint['state_dict'])
    vlm=None
    vlm2=None
    if vlm_adapter:
        from vlm import VLM
        from mosaic import Mosaic
        from vlm_data import local_prompt,annotate_landmarks
        if start_context:
            from vlm_data import global_prompt as local_prompt
        if vlm_adapter in ('base8','base4'):
            size='8B' if vlm_adapter=='base8' else '4B'
            vlm=VLM(path='/opt/checkpoints/hf/Qwen3-VL-'+size+'-Instruct')
        else:vlm=VLM(vlm_adapter)
        if vlm_adapter2:vlm2=VLM(vlm_adapter2)
        if building_head and not density_buildings_only:(vlm2 or vlm).load_building_head(building_head)
    density_other=VLM(density_ensemble) if density_ensemble else None
    if density_buildings_only and not density_other:
        raise ValueError('Separate building predictions require a second density encoder.')
    if density_other:
        if not vlm2 or vlm2.mode!='mdn' or density_other.mode!='mdn':raise ValueError('Density ensembling requires two trained density localizers.')
        if density_building_head:density_other.load_building_head(density_building_head)
    stopping_vlm=VLM(stop_vlm_path) if stop_vlm_path else None
    from decisions import DecisionRecorder,confidence_features,Stopper,Fusion
    recorder=DecisionRecorder(collect_decisions,env) if collect_decisions else None
    stopper=Stopper(stopper_path,stopper_threshold) if stopper_path else None
    fusion=Fusion(fusion_path) if fusion_path else None
    stop_records=[];stop_targets=None
    if collect_stops:
        if not hasattr(env,'nav'):raise ValueError('Stopping calibration requires the supplied local training simulator.')
        stop_targets={e['episode_id']:np.asarray(e['goal'][:2]) for e in env.nav.episodes}
    n=0;t0=time.time()
    collected=None;training_targets=None
    if collect_dir:
        if not hasattr(env,'nav'):raise ValueError('Training collection requires the supplied local training environment.')
        os.makedirs(collect_dir,exist_ok=True)
        collected=open(collect_dir+'/samples.jsonl','w')
        training_targets={e['episode_id']:e['goal'] for e in env.nav.episodes}
    while (batch:=env.next_batch(rgb_size=0 if no_vision and not vlm else rgb_size,depth_size=256 if extra_channels else 0,gsam=True)) is not None:
        es=batch.episodes;N=len(es)
        text=torch.from_numpy(textenc([language_prompt(e,scenes[e['scene']]) for e in es])).cuda().float()
        ft=[spatial_features(e,scenes[e['scene']],grid_size) for e in es]
        base=torch.from_numpy(np.stack([f[0] for f in ft])).cuda();lms=torch.from_numpy(np.stack([f[1] for f in ft])).cuda()
        worlds=torch.from_numpy(np.stack([grid_world(scenes[e['scene']],grid_size) for e in es])).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prior=torch.cat([priornet(base[i:i+32],lms[i:i+32],text[i:i+32]).float() for i in range(0,N,32)])
        allowed=(base[:,6:10]>=0).all(1)
        if bound_mask:prior=prior.masked_fill(~allowed,-100)
        features=torch.zeros((N,1024,grid_size,grid_size),device='cuda',dtype=torch.bfloat16)
        counts=torch.zeros((N,1,grid_size,grid_size),device='cuda')
        mask=torch.zeros((N,1,grid_size,grid_size),device='cuda');gsam=torch.zeros((N,2,grid_size,grid_size),device='cuda')
        extra=torch.zeros((N,extra_channels,grid_size,grid_size),device='cuda') if extra_channels else None
        if recorder:recorder.start(es,text)
        coarse_logits=prior
        if second_prior:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                alternate=torch.cat([second_prior(base[i:i+32],lms[i:i+32],text[i:i+32]).float() for i in range(0,N,32)])
            coarse_logits=.25*prior+.75*alternate
        old_goals=best_pixel(coarse_logits,coarse_radius*grid_size/410 if coarse_radius else pixel_radius,valid=allowed if bound_mask else None).cpu().numpy();stable=np.zeros(N,np.int32)
        coarse=np.stack([pixel_world(p,scenes[e['scene']],grid_size) for p,e in zip(old_goals,es)])
        refining=np.zeros(N,bool)
        if vlm:
            mosaics=[Mosaic(scenes[e['scene']],ppm=max(4.,vlm_pixels/vlm_side)) for e in es]
            vlm_scores=torch.zeros_like(prior);candidate_scores=torch.zeros_like(prior);query_count=np.zeros(N,int);last_query=np.full(N,-100)
            query_pose=np.full((N,2),1e9);last_visible=np.ones(N,bool);last_stop_query=np.full(N,-100)
        while batch.active:
            ids=batch.active;obs=batch.obs;step=int(obs['step'][0]);idx=torch.tensor(ids,device='cuda');poses=obs['pose'];near_stop_flags=np.zeros(N,bool)
            if vlm:
                for k,i in enumerate(ids):mosaics[i].add(obs['rgb'][k],poses[k])
            gs=np.stack([obs['gsam_target'],obs['gsam_surroundings']],1).astype(np.float32)
            gs=torch.from_numpy(gs).cuda();gs=F.interpolate(gs,size=(grid_size,grid_size),mode='area');gsam[idx]=torch.maximum(gsam[idx],gs)
            xy=worlds[idx]-torch.from_numpy(poses[:,:2].astype(np.float32)).cuda()[:,None,None,:]
            yaw=torch.from_numpy(poses[:,3].astype(np.float32)).cuda();c=yaw.cos()[:,None,None];s=yaw.sin()[:,None,None]
            inside=((xy[...,0]*c+xy[...,1]*s).abs()<=48)&((-xy[...,0]*s+xy[...,1]*c).abs()<=48)
            if extra_channels:
                depth=torch.from_numpy(obs['depth']).cuda()
                grid=torch.stack(((xy[...,0]*s-xy[...,1]*c)/50,(-xy[...,0]*c-xy[...,1]*s)/50),-1)
                values=F.grid_sample(depth[:,None],grid,align_corners=True)[:,0]
                h=(50-values)/20;valid=values<torch.as_tensor(poses[:,2],device='cuda')[:,None,None]+.5
                ex=torch.stack((h,valid.float()),1)
                extra[idx]=torch.where(inside[:,None],ex,extra[idx])
            if no_vision:mask[idx]=torch.maximum(mask[idx],inside[:,None].float())
            elif step%vision_every==0:
                for k in range(0,len(ids),12):
                    ix=idx[k:k+12]
                    images=[north_image(obs['rgb'][j],poses[j],scenes[es[ids[j]]['scene']]['ground_level']) for j in range(k,min(k+12,len(ids)))]
                    f=visenc.tensor(images).float()
                    grid=xy[k:k+12].clone();grid[...,0]/=72;grid[...,1]/=-72
                    warped=F.grid_sample(f,grid,align_corners=False,mode='bilinear').to(torch.bfloat16)
                    m=inside[k:k+12,None]
                    if average_vision:
                        old_count=counts[ix];new_count=old_count+m.float()
                        value=(features[ix].float()*old_count+warped.float()*m)/new_count.clamp_min(1)
                        features[ix]=value.to(torch.bfloat16);counts[ix]=new_count
                    else:features[ix]=torch.where(m,warped,features[ix])
                    mask[ix]=torch.maximum(mask[ix],m.float())
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=torch.cat([refiner(base[ix],lms[ix],text[ix],features[ix],gsam[ix],mask[ix],prior[ix],extra[ix] if extra_channels else None).float() for ix in idx.split(32)])
            if recorder or stopper or fusion:dense_scores=logits.clone()
            if vlm:
                requests=[]
                for k,i in enumerate(ids):
                    near=np.linalg.norm(coarse[i]-poses[k,:2])<approach_radius or refining[i] or step>=15
                    due=step-last_query[i]>=query_interval
                    if adaptive_query:
                        moved=np.linalg.norm(query_pose[i]-poses[k,:2])
                        oldg=pixel_world(old_goals[i],scenes[es[i]['scene']],grid_size)
                        close=np.linalg.norm(oldg-poses[k,:2])<12
                        due=(due and moved>18) or (close and moved>8 and step>last_query[i])
                    if near and query_count[i]<(max_queries+(2 if requery_unseen and not last_visible[i] else 0)) and step>=2 and due:
                        requests.append((k,i))
                if requests:
                    import re
                    request_sides=[building_side if building_side and re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',es[i]['target'],re.I) else vlm_side for k,i in requests]
                    if requery_unseen:request_sides=[224. if not last_visible[i] else side for (k,i),side in zip(requests,request_sides)]
                    images=[mosaics[i].crop(poses[k,:2],side=side,size=vlm_pixels) for (k,i),side in zip(requests,request_sides)]
                    prompts=[local_prompt(es[i],scenes[es[i]['scene']],poses[k,:2],side=side,overlay=vlm.overlay,rich=vlm.rich) for (k,i),side in zip(requests,request_sides)]
                    if vlm.overlay:images=[annotate_landmarks(im,es[i],scenes[es[i]['scene']],poses[k,:2],side=side) for im,(k,i),side in zip(images,requests,request_sides)]
                    if collected:
                        for image,prompt,(k,i),side in zip(images,prompts,requests,request_sides):
                            target=np.array(training_targets[es[i]['episode_id']][:2]);offset=target-poses[k,:2]
                            point=[int(round(offset[0]/side*1000+500)),int(round(500-offset[1]/side*1000))]
                            bounds=scenes[es[i]['scene']]['bounds'];col=int((target[0]-bounds[0])*grid_size/410);row=int((bounds[3]-target[1])*grid_size/410)
                            visible=bool(0<=col<grid_size and 0<=row<grid_size and mask[i,0,row,col]>.5 and all(0<=p<1000 for p in point))
                            name=es[i]['episode_id']+'_'+str(step)+'.jpg';image.save(collect_dir+'/'+name,quality=92)
                            record=dict(image=name,prompt=prompt,answer=json.dumps(dict(point=point,visible=visible),separators=(',',':')),scene=es[i]['scene'],episode_id=es[i]['episode_id'])
                            collected.write(json.dumps(record)+'\n')
                        collected.flush()
                    if vlm.dual:
                        from vlm_data import context_prompt,annotate_context
                        second_images=[]
                        for (k,i),side in zip(requests,request_sides):
                            scene=scenes[es[i]['scene']];bounds=scene['bounds'];center=np.array([bounds[0]+205,bounds[3]-205])
                            im=mosaics[i].crop(center,side=410,size=640)
                            second_images.append(annotate_context(im,es[i],scene,center,poses[k,:2],side))
                        images=[[im,second] for im,second in zip(images,second_images)]
                        prompts=[context_prompt(p) for p in prompts]
                    route_indices=None
                    if sparse_routing and route_vehicles and vlm2:
                        route_indices=[j for j,(_,i) in enumerate(requests) if re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',es[i]['target'],re.I) or (building_head and re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',es[i]['target'],re.I))]
                        generator_indices=[j for j in range(len(requests)) if j not in route_indices]
                        answers=[(np.array([500.,500.]),False) for _ in requests]
                        if generator_indices:
                            for j,answer in zip(generator_indices,vlm([images[j] for j in generator_indices],[prompts[j] for j in generator_indices])):answers[j]=answer
                    else:answers=vlm(images,prompts)
                    if near_stop and vlm.near:
                        for (_,i),prob in zip(requests,vlm.last_near):near_stop_flags[i]=prob>=near_stop
                    answers2=None
                    if vlm2 or view_jitter or reflect_view:
                        second=vlm2 or vlm
                        shifts=np.array([20.,-20.]) if view_jitter else np.array([0.,0.])
                        centers2=[poses[k,:2]+shifts for k,i in requests]
                        images2=[mosaics[i].crop(center,side=side,size=density_pixels if density_pixels and second.mode=='mdn' else vlm_pixels) for center,(k,i),side in zip(centers2,requests,request_sides)]
                        prompts2=[local_prompt(es[i],scenes[es[i]['scene']],center,side=side,overlay=second.overlay,rich=second.rich) for center,(k,i),side in zip(centers2,requests,request_sides)]
                        if second.overlay:images2=[annotate_landmarks(im,es[i],scenes[es[i]['scene']],center,side=side) for im,center,(k,i),side in zip(images2,centers2,requests,request_sides)]
                        if reflect_view:
                            from vlm_data import reflect_sample
                            transformed=[reflect_sample(im,p,'{"point":[500,500],"visible":false}',horizontal=True) for im,p in zip(images2,prompts2)]
                            images2=[v[0] for v in transformed];prompts2=[v[1] for v in transformed]
                        density_indices=None
                        if route_indices is not None:
                            answers2=[(np.array([500.,500.]),False) for _ in requests]
                            density_indices={j:q for q,j in enumerate(route_indices)}
                            if route_indices:
                                for j,answer in zip(route_indices,second([images2[j] for j in route_indices],[prompts2[j] for j in route_indices])):answers2[j]=answer
                        else:answers2=second(images2,prompts2)
                        if density_other:
                            from mdn import average_densities
                            ensemble_images=[images2[j] for j in route_indices] if route_indices is not None else images2
                            ensemble_prompts=[prompts2[j] for j in route_indices] if route_indices is not None else prompts2
                            if ensemble_images:
                                density_other(ensemble_images,ensemble_prompts)
                                if density_buildings_only:
                                    chosen=[]
                                    for prompt in ensemble_prompts:
                                        target=re.search(r'Target: ([^\n]*)',prompt)
                                        chosen.append(bool(target and re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',target[1],re.I) and not re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',target[1],re.I)))
                                    choose=torch.tensor(chosen,device='cuda')
                                    second.last_density=tuple(torch.where(choose.reshape(-1,*([1]*(p.ndim-1))),q,p) for p,q in zip(second.last_density,density_other.last_density))
                                else:second.last_density=average_densities(second.last_density,density_other.last_density)
                        if reflect_view:answers2=[(np.array([1000-p[0],p[1]]),v) for p,v in answers2]
                    for request_index,((k,i),(point,visible)) in enumerate(zip(requests,answers)):
                        side=request_sides[request_index]
                        target=poses[k,:2]+np.array([(point[0]-500)*side/1000,(500-point[1])*side/1000])
                        bounds=scenes[es[i]['scene']]['bounds'];target=np.clip(target,[bounds[0],bounds[1]],[bounds[2],bounds[3]])
                        delta=worlds[i]-torch.as_tensor(target,device='cuda',dtype=torch.float32)
                        sigma=18. if visible else 40.
                        score=-(delta*delta).sum(-1)/(2*sigma*sigma)
                        new_score=score.clamp(-12,0)*(1. if visible else .4)
                        if mdn_density and vlm.mode in ('mdn','patch'):
                            from mdn import log_density
                            params=tuple(p[request_index:request_index+1] for p in vlm.last_density)
                            coords=(worlds[i]-torch.tensor(poses[k,:2],device='cuda',dtype=torch.float32))/side
                            coords=torch.stack((coords[...,0]+.5,.5-coords[...,1]),-1).reshape(1,-1,2)
                            if vlm.mode=='patch':
                                from patch_localizer import spatial_log_density
                                density=spatial_log_density(vlm.last_patch[request_index:request_index+1],params,coords).reshape(grid_size,grid_size)
                            else:density=log_density(params,coords).reshape(grid_size,grid_size)
                            new_score=(density-density.max()).clamp(-12,0)
                        if answers2:
                            point2,visible2=answers2[request_index]
                            target2=centers2[request_index]+np.array([(point2[0]-500)*side/1000,(500-point2[1])*side/1000])
                            target2=np.clip(target2,[bounds[0],bounds[1]],[bounds[2],bounds[3]])
                            delta2=worlds[i]-torch.as_tensor(target2,device='cuda',dtype=torch.float32);sigma2=18. if visible2 else 40.
                            score2=(-(delta2*delta2).sum(-1)/(2*sigma2*sigma2)).clamp(-12,0)*(1. if visible2 else .4)
                            if ensemble_density:
                                if second.mode in ('mdn','patch') and (density_indices is None or request_index in density_indices):
                                    from mdn import log_density
                                    density_index=request_index if density_indices is None else density_indices[request_index]
                                    params=tuple(p[density_index:density_index+1] for p in second.last_density)
                                    coords=(worlds[i]-torch.as_tensor(centers2[request_index],device='cuda',dtype=torch.float32))/side
                                    coords=torch.stack((coords[...,0]+.5,.5-coords[...,1]),-1).reshape(1,-1,2)
                                    if second.mode=='patch':
                                        from patch_localizer import spatial_log_density
                                        score2=spatial_log_density(second.last_patch[density_index:density_index+1],params,coords).reshape(grid_size,grid_size)
                                    else:score2=log_density(params,coords).reshape(grid_size,grid_size)
                                    score2=(score2-score2.max()).clamp(-12,0)
                                new_score-=torch.logsumexp(new_score.flatten(),0)
                                score2-=torch.logsumexp(score2.flatten(),0)
                            if route_vehicles:
                                is_vehicle=bool(re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',es[i]['target'],re.I))
                                is_building=building_head and bool(re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',es[i]['target'],re.I))
                                if is_vehicle or is_building:new_score=score2/vlm_strength*(vehicle_strength if is_vehicle else 1.)
                            else:
                                new_score=torch.logaddexp(new_score+np.log(1-ensemble_weight),score2+np.log(ensemble_weight))
                            new_score-=new_score.max()
                        if query_count[i]>0 and temporal_weight>0:
                            new_score=(1-temporal_weight)*new_score+temporal_weight*vlm_scores[i]
                            new_score-=new_score.max()
                        vlm_scores[i]=new_score
                        if not visible and invisible_penalty>0:
                            region=(xy[k].abs().amax(-1)<side/2).float()*mask[i,0]
                            vlm_scores[i]-=invisible_penalty*region
                        last_query[i]=step;query_count[i]+=1;query_pose[i]=poses[k,:2];last_visible[i]=visible
                logits+=vlm_scores[idx]*vlm_strength
            if stopping_vlm and not rescore_near:
                checks=[]
                for k,i in enumerate(ids):
                    g=pixel_world(old_goals[i],scenes[es[i]['scene']],grid_size)
                    eligible=step>=2 if stop_all_views else refining[i] and query_count[i]>=1 and np.linalg.norm(g-poses[k,:2])<40
                    if eligible and step-last_stop_query[i]>=2:
                        checks.append((k,i))
                if checks:
                    images=[mosaics[i].crop(poses[k,:2],side=160,size=stop_pixels or vlm_pixels) for k,i in checks]
                    prompts=[local_prompt(es[i],scenes[es[i]['scene']],poses[k,:2],side=160) for k,i in checks]
                    probabilities=stopping_vlm.near_probability(images,prompts)
                    for (k,i),probability in zip(checks,probabilities):
                        near_stop_flags[i]=probability>=stop_prob;last_stop_query[i]=step
                        if collect_stops:
                            ep=es[i];label=np.linalg.norm(stop_targets[ep['episode_id']]-poses[k,:2])<=20
                            stop_records.append(dict(episode_id=ep['episode_id'],scene=ep['scene'],step=step,probability=probability,near=bool(label)))
            learned_stop=None;decision_features=None
            if recorder or stopper or fusion:
                decision_features=confidence_features(logits,dense_scores,prior[idx],worlds[idx],poses,gsam[idx],mask[idx],coarse[ids],old_goals[ids],stable[ids],vlm_scores[idx],query_count[ids],last_query[ids],query_pose[ids],step)
                if stopper:learned_stop=stopper(decision_features,text[idx])
                if fusion:logits=torch.where(torch.as_tensor(query_count[ids]>0,device='cuda')[:,None,None],fusion(decision_features,text[idx],dense_scores,vlm_scores[idx]),logits)
            if bound_mask:logits=logits.masked_fill(~allowed[idx],-100)
            reachable=allowed[idx] if bound_mask else None
            if budget_aware:
                distance=torch.linalg.vector_norm(xy,dim=-1)
                bearing=(torch.atan2(xy[...,1],xy[...,0])-yaw[:,None,None]+np.pi)%(2*np.pi)-np.pi
                turns=torch.ceil((bearing.abs()-np.pi/6).clamp_min(0)/(np.pi/6))
                cost=distance/4.8+turns+1
                reachable=(cost<=5*(20-step))|(distance<5)
                if bound_mask:reachable &= allowed[idx]
            if decode_scale>1:
                fine=F.interpolate(logits[:,None],scale_factor=decode_scale,mode='bilinear',align_corners=False)[:,0]
                valid=F.interpolate(reachable[:,None].float(),scale_factor=decode_scale,mode='nearest')[:,0].bool() if reachable is not None else None
                pixels=(best_pixel(fine,pixel_radius*decode_scale,valid=valid).float()+.5)/decode_scale-.5
                pixels=pixels.cpu().numpy()
            else:pixels=best_pixel(logits,pixel_radius,valid=reachable,tie_break=mass_tie).cpu().numpy()
            if rescore_near and stopping_vlm:
                candidates=[];candidate_rows=[]
                for k,i in enumerate(ids):
                    if last_query[i]!=step:continue
                    if rescore_nonvehicle and re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',es[i]['target'],re.I):continue
                    center=pixel_world(pixels[k],scenes[es[i]['scene']],grid_size)
                    candidates.extend([center+np.array([dx,dy]) for dy in [-20.,0.,20.] for dx in [-20.,0.,20.]])
                    candidate_rows.extend([i]*9)
                if candidates:
                    images=[mosaics[i].crop(center,side=160,size=stop_pixels or 640) for i,center in zip(candidate_rows,candidates)]
                    prompts=[local_prompt(es[i],scenes[es[i]['scene']],center,side=160) for i,center in zip(candidate_rows,candidates)]
                    probabilities=np.asarray(stopping_vlm.near_probability(images,prompts)).reshape(-1,9)
                    for j,prob in enumerate(probabilities):
                        i=candidate_rows[j*9];best=int(prob.argmax());candidate_scores[i]=0
                        if prob[best]>.6 and prob[best]>prob[4]+.1:
                            delta=worlds[i]-torch.as_tensor(candidates[j*9+best],device='cuda',dtype=torch.float32)
                            candidate_scores[i]=(-(delta*delta).sum(-1)/(2*20.**2)).clamp(-12,0)*near_weight
                logits+=candidate_scores[idx]
                pixels=best_pixel(logits,pixel_radius,valid=reachable).cpu().numpy()
            actions=[]
            confidence=None
            if early_stop>0:
                prob=logits.flatten(1).softmax(1).reshape_as(logits)
                distance=torch.linalg.vector_norm(xy,dim=-1)
                confidence=(prob*(distance<=20)).sum((1,2)).cpu().numpy()
            mass_stop_flags=None
            if mass_stop:
                probability=logits.flatten(1).softmax(1).reshape_as(logits)
                goals=torch.stack([worlds[i,int(p[1]),int(p[0])] for i,p in zip(ids,pixels)])
                around_goal=torch.linalg.vector_norm(worlds[idx]-goals[:,None,None],dim=-1)<=20
                around_current=torch.linalg.vector_norm(xy,dim=-1)<=20
                current_mass=(probability*around_current).sum((1,2));goal_mass=(probability*around_goal).sum((1,2))
                mass_stop_flags=((current_mass>=goal_mass*mass_stop)&(current_mass>.5)).cpu().numpy()
            for k,i in enumerate(ids):
                g=pixel_world(pixels[k],scenes[es[i]['scene']],grid_size);dist=np.linalg.norm(g-poses[k,:2])
                if np.linalg.norm(coarse[i]-poses[k,:2])<approach_radius or step>=16:refining[i]=True
                if not refining[i]:g=coarse[i];dist=np.linalg.norm(g-poses[k,:2])
                stable[i]=stable[i]+1 if np.linalg.norm(pixels[k]-old_goals[i])<2*grid_size/80 else 0
                old_goals[i]=pixels[k]
                enough_queries=not vlm or query_count[i]>=2
                if requery_unseen and vlm and not last_visible[i]:enough_queries=query_count[i]>=max_queries+2
                if vlm and adaptive_query and query_count[i]>=1 and np.linalg.norm(query_pose[i]-poses[k,:2])<8:enough_queries=True
                confident=confidence is not None and confidence[k]>=early_stop and step>=2
                if (dist<stop_radius and stable[i]>=1 and step>=2 and enough_queries) or (mass_stop_flags is not None and mass_stop_flags[k] and enough_queries and step>=2 and stable[i]>=1) or near_stop_flags[i] or confident or (learned_stop is not None and learned_stop[k] and step>=2 and query_count[i]>=1) or step>=20:actions.append({'stop':True})
                else:
                    if steering:
                        from controller import steering_goal
                        actions.append({'goal':steering_goal(poses[k],g)})
                    else:actions.append({'goal':g.tolist()})
            if recorder:recorder.add(decision_features,ids,poses,step,actions,dense_scores,vlm_scores[idx])
            batch.step(actions)
        if recorder:recorder.save(n)
        n+=N;print(json.dumps(dict(episodes=n,elapsed=round(time.time()-t0,1))),flush=True)
    if collected:collected.close()
    if collect_stops:json.dump(dict(checks=stop_records,episodes=env.results()[1]),open(collect_stops,'w'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--train-check',type=int,default=0);p.add_argument('--episodes');p.add_argument('--prior',default='artifacts/prior.pt');p.add_argument('--visual',default='artifacts/visual.pt');p.add_argument('--no-vision',action='store_true');p.add_argument('--vlm');p.add_argument('--vlm-strength',type=float,default=1.);p.add_argument('--average-vision',action='store_true');p.add_argument('--stop-radius',type=float,default=5.);p.add_argument('--early-stop',type=float,default=0.);p.add_argument('--vlm-side',type=float,default=160.);p.add_argument('--vlm-pixels',type=int,default=640);p.add_argument('--invisible-penalty',type=float,default=0.);p.add_argument('--budget-aware',action='store_true');p.add_argument('--max-queries',type=int,default=3);p.add_argument('--query-interval',type=int,default=3);p.add_argument('--adaptive-query',action='store_true');p.add_argument('--temporal-weight',type=float,default=0.);p.add_argument('--collect');p.add_argument('--vlm2');p.add_argument('--ensemble-weight',type=float,default=.5);p.add_argument('--steering',action='store_true');p.add_argument('--rgb-size',type=int,default=512);p.add_argument('--view-jitter',action='store_true');p.add_argument('--approach-radius',type=float,default=30.);p.add_argument('--collect-decisions');p.add_argument('--stopper');p.add_argument('--stopper-threshold',type=float,default=.05);p.add_argument('--mdn-density',action='store_true');p.add_argument('--fusion');p.add_argument('--building-side',type=float,default=0.);p.add_argument('--bound-mask',action='store_true');p.add_argument('--ensemble-density',action='store_true');p.add_argument('--start-context',action='store_true');p.add_argument('--mass-tie',type=float,default=0.);p.add_argument('--requery-unseen',action='store_true');p.add_argument('--mass-stop',type=float,default=0.);p.add_argument('--near-stop',type=float,default=0.);p.add_argument('--route-vehicles',action='store_true');p.add_argument('--coarse-prior2');p.add_argument('--decode-scale',type=int,default=1);p.add_argument('--reflect-view',action='store_true');p.add_argument('--stop-vlm');p.add_argument('--stop-prob',type=float,default=.98);p.add_argument('--building-head');p.add_argument('--vehicle-strength',type=float,default=1.);p.add_argument('--collect-stops');p.add_argument('--stop-all-views',action='store_true');p.add_argument('--density-pixels',type=int,default=0);p.add_argument('--stop-pixels',type=int,default=0);p.add_argument('--sparse-routing',action='store_true');p.add_argument('--coarse-radius',type=float,default=0.);p.add_argument('--rescore-near',action='store_true');p.add_argument('--near-weight',type=float,default=2.);p.add_argument('--rescore-nonvehicle',action='store_true');p.add_argument('--density-ensemble');p.add_argument('--density-building-head');p.add_argument('--density-buildings-only',action='store_true');a=p.parse_args()
    options=dict(no_vision=a.no_vision,vlm_adapter=a.vlm,vlm_strength=a.vlm_strength,average_vision=a.average_vision,stop_radius=a.stop_radius,early_stop=a.early_stop,vlm_side=a.vlm_side,vlm_pixels=a.vlm_pixels,invisible_penalty=a.invisible_penalty,budget_aware=a.budget_aware,max_queries=a.max_queries,query_interval=a.query_interval,adaptive_query=a.adaptive_query,temporal_weight=a.temporal_weight,collect_dir=a.collect,vlm_adapter2=a.vlm2,ensemble_weight=a.ensemble_weight,steering=a.steering,rgb_size=a.rgb_size,view_jitter=a.view_jitter,approach_radius=a.approach_radius,collect_decisions=a.collect_decisions,stopper_path=a.stopper,stopper_threshold=a.stopper_threshold,mdn_density=a.mdn_density,fusion_path=a.fusion,building_side=a.building_side,bound_mask=a.bound_mask,ensemble_density=a.ensemble_density,start_context=a.start_context,mass_tie=a.mass_tie,requery_unseen=a.requery_unseen,mass_stop=a.mass_stop,near_stop=a.near_stop,route_vehicles=a.route_vehicles,coarse_prior2=a.coarse_prior2,decode_scale=a.decode_scale,reflect_view=a.reflect_view,stop_vlm_path=a.stop_vlm,stop_prob=a.stop_prob,building_head=a.building_head,vehicle_strength=a.vehicle_strength,collect_stops=a.collect_stops,stop_all_views=a.stop_all_views,density_pixels=a.density_pixels,stop_pixels=a.stop_pixels,sparse_routing=a.sparse_routing,coarse_radius=a.coarse_radius,rescore_near=a.rescore_near,near_weight=a.near_weight,rescore_nonvehicle=a.rescore_nonvehicle,density_ensemble=a.density_ensemble,density_building_head=a.density_building_head,density_buildings_only=a.density_buildings_only)
    if a.train_check or a.episodes:
        from citynav.local import LocalEnv
        env=LocalEnv('/app/data/train',limit=a.train_check or None,episode_ids=json.load(open(a.episodes)) if a.episodes else None);run(env,a.prior,a.visual,**options);summary,per=env.results();print(json.dumps(summary,indent=2))
        from pathlib import Path
        import re
        diagnostics={};lookup={e['episode_id']:e for e in env.nav.episodes}
        for row in per:
            target=lookup[row['episode_id']]['target'].lower()
            category='vehicle' if re.search(r'\b(car|van|truck|bus|vehicle|cars)\b',target) else 'building' if re.search(r'\b(building|house|roof|warehouse|bungalow|church)\b',target) else 'other'
            diagnostics.setdefault(category,[]).append(row['success'])
        print(json.dumps(dict(by_target={k:dict(n=len(v),sr=float(np.mean(v))) for k,v in diagnostics.items()})),flush=True)
        tag=Path(a.vlm or 'none').name+'_'+str(time.time_ns())
        json.dump(dict(arguments=vars(a),metrics=summary,episodes=per),open('logs/result_'+tag+'.json','w'))
        json.dump(per,open('logs/last_visual_episodes.json','w'))
    else:
        from citynav.client import connect
        run(connect(a.input),a.prior,a.visual,**options)

if __name__=='__main__':main()
