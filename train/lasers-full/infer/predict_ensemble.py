import json,time
from pathlib import Path
import numpy as np,torch,joblib
from PIL import Image
from infer_core import Pipeline,BASE,CATEGORIES
from ensemble_core import align,choose_masks

def run(args,config,rows_override=None):
 root=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);rows=json.load(open(root/'queries.json')) if rows_override is None else list(rows_override)
 if args.ids:
  ids=set(json.load(open(args.ids)));rows=[r for r in rows if r['id'] in ids]
 if args.limit:rows=rows[:args.limit]
 rows=rows[args.shard::args.shards];cfg=dict(config);cfg.pop('router_checkpoint',None)
 primary=Pipeline(cfg,args.device);secondary=Pipeline(config['second_grounder'],args.device,sam=False);router=None
 third=Pipeline(config['third_grounder'],args.device,sam=False) if config.get('third_grounder') else None
 if config.get('ensemble_router_checkpoint'):
  router=joblib.load(BASE/config['ensemble_router_checkpoint']);router['model'].n_jobs=1
 if third is not None:
  router=joblib.load(BASE/config['multi_router_checkpoint']) if config.get('multi_router_checkpoint') else None
  if router is not None:router['model'].n_jobs=1
 refiner=None
 if config.get('component_checkpoint'):
  from component_refine import ComponentRefiner
  refiner=ComponentRefiner(BASE/config['component_checkpoint'],args.device,BASE/config['component_gate_checkpoint'] if config.get('component_gate_checkpoint') else None,second_checkpoint=BASE/config['component_second_checkpoint'] if config.get('component_second_checkpoint') else None,second_weight=config.get('component_second_weight',.5))
 start=time.time();batch=config.get('batch',4)
 for offset in range(0,len(rows),batch):
  part=rows[offset:offset+batch];images=[Image.open(root/'images'/r['image']).convert('RGB') for r in part];queries=[r['query'] for r in part];first,_=primary.ground(images,queries)
  if config['second_grounder'].get('schema')=='conditional':
   from conditional_ground import conditional_ground
   second=conditional_ground(secondary,images,queries,first,batch)
  else:second,_=secondary.ground(images,queries)
  if third is not None and config['third_grounder'].get('schema')=='conditional':
   from conditional_ground import conditional_ground
   third_targets=conditional_ground(third,images,queries,first,batch)
  else:third_targets=third.ground(images,queries)[0] if third is not None else [None]*len(part)
  for r,im,t1,t2,t3 in zip(part,images,first,second,third_targets):
   if not t1 and not t2 and not t3:t1=[{'category':'building','boxes':[]}]
   for group in [t1,t2]+([t3] if t3 is not None else []):
    for target in group:target.update(_query=r['query'],_target_count=len(group))
   if third is not None:
    from multi_ensemble import align_many,choose
    targets,indices=align_many([t1,t2,t3])
   else:targets,i1,i2=align(t1,t2)
   for target in targets:target.update(_query=r['query'],_target_count=len(targets))
   if config.get('component_family_proposals',False) or config.get('secondary_seg_proposals_only',False):sem,proposals=primary.semantic(im,targets,proposals=True)
   else:sem=primary.semantic(im,targets);proposals=sem
   # All prompts here belong to this one query; share its image encoding.
   if third is not None:
    all_sam=primary.sam_masks(im,t1+t2+t3);s1=all_sam[:len(t1)];s2=all_sam[len(t1):len(t1)+len(t2)];s3=all_sam[len(t1)+len(t2):]
   elif config.get('sam_share_prompts',False):
    all_sam=primary.sam_masks(im,t1+t2);s1=all_sam[:len(t1)];s2=all_sam[len(t1):]
   else:s1=primary.sam_masks(im,t1);s2=primary.sam_masks(im,t2)
   masks=choose(sem,[s1,s2,s3],targets,[t1,t2,t3],indices,CATEGORIES,router) if third is not None else choose_masks(sem,s1,s2,targets,t1,t2,i1,i2,CATEGORIES,router)
   if refiner is not None and config.get('component_prune_threshold',0)>0:masks=refiner.prune(im,targets,masks,config['component_prune_threshold'])
   if refiner is not None:masks=refiner.refine(im,targets,proposals,masks,threshold=config.get('component_threshold',.7),max_overlap=config.get('component_max_overlap',.05),skip_spatial=config.get('component_skip_spatial',True),sam_predictor=primary.sam_masks if config.get('component_sam',False) else None)
   for k,mask in enumerate(masks,1):Image.fromarray(mask).save(out/f"{r['id']}_{k}.png")
  if offset%40==0:print(f'ensemble shard {args.shard}: {min(offset+batch,len(rows))}/{len(rows)}, elapsed {time.time()-start:.1f}s',flush=True)
 print(f'ensemble shard {args.shard}: completed {len(rows)} queries in {time.time()-start:.1f}s',flush=True)
