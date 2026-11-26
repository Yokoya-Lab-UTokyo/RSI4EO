"""Launch independent GPU workers; only public input images and bundled models are read."""
import json,os,subprocess,sys
from pathlib import Path
cfg=json.load(open(Path(__file__).with_name('config.json')))
kind=cfg.pop('kind');workers=cfg.pop('workers',4);overlap=cfg.pop('overlap',False)
visual_overlap=cfg.pop('visual_overlap',False)
image_score_power=cfg.pop('image_score_power',0.)
overlap_mode=cfg.pop('overlap_mode','average')
args=[]
for key,value in cfg.items():
    if value is None or value is False:continue
    args.append('--'+key.replace('_','-'))
    if value is not True:args.extend([str(x) for x in value] if isinstance(value,list) else [str(value)])
procs=[];errors=[]
# Single GPU: the four shards all run on the one visible GPU,
# INFER_PARALLEL of them at a time (default 1, i.e. one after another).
gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0];parallel=max(1,int(os.environ.get('INFER_PARALLEL','1')))
for i in range(workers):
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu;env['OMP_NUM_THREADS']='3';env['OPENBLAS_NUM_THREADS']='1'
    procs.append(subprocess.Popen([sys.executable,'predict_'+kind+'.py','--input',sys.argv[1],'--output',sys.argv[2],'--shard',str(i),'--shards',str(workers)]+args,env=env))
    if len(procs)>=parallel:errors.append(procs.pop(0).wait())
errors+=[p.wait() for p in procs]
if any(errors):raise SystemExit('inference worker error: '+str(errors))
if kind=='combo' or 'profiles' in cfg:
    import shutil
    shutil.rmtree(Path(sys.argv[2])/'.members',ignore_errors=True)

if overlap or visual_overlap:
    from overlap_fuse import fuse
    fuse(sys.argv[1],sys.argv[2],.5 if overlap_mode=='add' else .9,visual=visual_overlap,mode=overlap_mode)

if image_score_power:
    from inference_utils import write_predictions
    count=0
    for path in Path(sys.argv[2]).glob('*.json'):
        instances=json.loads(path.read_text()).get('instances',[])
        if instances:
            divisor=max(1e-6,max(instance['score'] for instance in instances))**image_score_power
            for instance in instances:instance['score']=min(1.,float(instance['score']/divisor))
            write_predictions(path,instances);count+=1
    print(f'Image confidence calibration processed {count} images',flush=True)
