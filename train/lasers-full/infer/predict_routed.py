"""Select a fixed trained ensemble independently from each query's wording."""
import copy,gc,json
from pathlib import Path
import joblib,torch
from infer_core import BASE
from predict_ensemble import run

def run_routed(args,config):
 rows=json.load(open(Path(args.input)/'queries.json'))
 if args.ids:
  ids=set(json.load(open(args.ids)));rows=[r for r in rows if r['id'] in ids]
 if args.limit:rows=rows[:args.limit]
 rows=rows[args.shard::args.shards]
 classifier=joblib.load(BASE/config['query_ensemble_router_checkpoint']);kinds=classifier.predict([r['query'] for r in rows]) if rows else []
 child=copy.copy(args);child.ids=None;child.limit=0;child.shards=1;child.shard=0
 for implicit,name in [(True,'implicit'),(False,'explicit')]:
  selected=[r for r,k in zip(rows,kinds) if bool(k)==implicit]
  if not selected:continue
  print(f'Query route shard {args.shard}: {name}, {len(selected)} queries',flush=True)
  run(child,config['query_ensembles'][name],rows_override=selected)
  gc.collect();torch.cuda.empty_cache()
