import argparse,json,time,traceback
from pathlib import Path
import numpy as np,torch
from PIL import Image
from infer_core import Pipeline,BASE

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--device',default='cuda:0');p.add_argument('--config',default='config.json');p.add_argument('--ids');p.add_argument('--save-raw');p.add_argument('--grounding');a=p.parse_args()
 torch.set_num_threads(8)
 cfg=json.load(open(BASE/a.config))
 if cfg.get('query_ensembles'):
  from predict_routed import run_routed
  return run_routed(a,cfg)
 if cfg.get('second_grounder'):
  from predict_ensemble import run
  return run(a,cfg)
 root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 rows=json.load(open(root/'queries.json'))
 if a.ids:
  ids=set(json.load(open(a.ids)));rows=[r for r in rows if r['id'] in ids]
 if a.limit:rows=rows[:a.limit]
 rows=rows[a.shard::a.shards]
 pipeline=Pipeline(cfg,a.device,qwen=not a.grounding,sam=cfg.get('use_sam',False) or a.save_raw is not None)
 refiner=None
 if cfg.get('component_checkpoint'):
  from component_refine import ComponentRefiner
  refiner=ComponentRefiner(BASE/cfg['component_checkpoint'],a.device,BASE/cfg['component_gate_checkpoint'] if cfg.get('component_gate_checkpoint') else None)
 if a.grounding:grounding=json.load(open(a.grounding))
 if a.save_raw:Path(a.save_raw).mkdir(parents=True,exist_ok=True)
 started=time.time();batch=cfg.get('batch',4)
 for off in range(0,len(rows),batch):
  part=rows[off:off+batch];images=[Image.open(root/'images'/r['image']).convert('RGB') for r in part]
  if a.grounding:
   ts=[grounding[r['id']]['targets'] for r in part];texts=[grounding[r['id']].get('text','') for r in part]
  else:ts,texts=pipeline.ground(images,[r['query'] for r in part])
  for r,im,targets,txt in zip(part,images,ts,texts):
   if not targets:targets=[{'category':'building','boxes':[]}]
   for target in targets:target.update(_query=r['query'],_target_count=len(targets))
   sem=pipeline.semantic(im,targets) if pipeline.seg is not None else [np.zeros((im.height,im.width),np.float32) for _ in targets]
   sam=pipeline.sam_masks(im,targets) if pipeline.sam is not None else None
   masks=pipeline.combine(sem,sam,targets)
   if refiner is not None and cfg.get('component_prune_threshold',0)>0:masks=refiner.prune(im,targets,masks,cfg['component_prune_threshold'])
   if refiner is not None:masks=refiner.refine(im,targets,sem,masks,threshold=cfg.get('component_threshold',.7),max_overlap=cfg.get('component_max_overlap',.05),skip_spatial=cfg.get('component_skip_spatial',True),sam_predictor=pipeline.sam_masks if cfg.get('component_sam',False) else None)
   for k,mask in enumerate(masks,1):Image.fromarray(mask).save(out/f"{r['id']}_{k}.png")
   if a.save_raw:
    np.savez_compressed(Path(a.save_raw)/f"{r['id']}.npz",sem=np.stack(sem).astype(np.float16),sam=np.stack(sam).astype(np.float16) if sam is not None else np.zeros(1))
    json.dump({'targets':targets,'text':txt},open(Path(a.save_raw)/f"{r['id']}.json",'w'))
  if off%40==0:print(f'shard {a.shard}: {min(off+batch,len(rows))}/{len(rows)}, elapsed {time.time()-started:.1f}s',flush=True)
 print(f'shard {a.shard}: completed {len(rows)} queries in {time.time()-started:.1f}s',flush=True)
if __name__=='__main__':main()
