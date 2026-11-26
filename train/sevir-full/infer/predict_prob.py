"""Independent, frozen-model inference, sharded over the available GPUs."""
import os,json,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.utils.data import DataLoader
from nowcast import Nowcaster,build_model,probabilities_to_vil
from radar_data import ForecastDataset
from inference_utils import predict_probabilities,smooth_probabilities,CompiledForecast

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='inference.json');ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1)
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(a.rank)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    device=torch.device('cuda',a.rank)
    cfg=json.load(open(a.config))
    assert not cfg.get('training_pool_only'), 'Choose a calibrated ensemble configuration, not a training pool.'
    models=[]
    for item in cfg['models']:
        ck=torch.load(item['path'],map_location='cpu',weights_only=False)
        m=build_model(ck['config']).to(device,memory_format=torch.channels_last).eval()
        m.load_state_dict(ck.get('ema',ck['model']))
        if cfg.get('compile',False):m=CompiledForecast(m,a.batch)
        models.append((m,item.get('weight',1)))
        del ck
    ds=ForecastDataset(a.input,a.rank,a.world,motion=any(m.motion for m,_ in models),flow_mode=cfg.get('flow_mode','standard'))
    loader=DataLoader(ds,batch_size=a.batch,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
    out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    began=time.time();done=0
    writer=ThreadPoolExecutor(max_workers=3)
    futures=[]
    for ids,x,f in loader:
        x=x.to(device,non_blocking=True,memory_format=torch.channels_last).float()/255
        f=f.to(device,non_blocking=True)
        probs=predict_probabilities(models,x,f,cfg.get('views'),[item.get('calibration') for item in cfg['models']],[item.get('scale',1) for item in cfg['models']],cfg.get('aggregation','mean'),cfg.get('precision','bfloat16'),cfg.get('calibration_order','view'))
        probs=smooth_probabilities(probs,cfg.get('smoothing'))
        pred=probabilities_to_vil(probs,cfg.get('cutoffs')).cpu().numpy()
        for fut in futures:fut.result()
        futures=[writer.submit(np.save,out/(i+'.npy'),y,allow_pickle=False) for i,y in zip(ids,pred)]
        done+=len(ids)
        if done%256<a.batch:print(f'GPU {a.rank}: {done}/{len(ds)} forecasts, {time.time()-began:.1f}s',flush=True)
    for fut in futures:fut.result()
    writer.shutdown()
    print(f'GPU {a.rank}: finished {done} forecasts in {time.time()-began:.1f}s',flush=True)
if __name__=='__main__':main()
