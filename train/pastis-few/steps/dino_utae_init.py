# Stage dino_utae_init of tools/stages.py.
import torch, json, numpy as np
from datetime import datetime
from dino_utae import DinoUTAE
from utae import prepare_raw
m=DinoUTAE(width=48)
ck=torch.load('weights/utae_ssl_semi3_s8000.pt',map_location='cpu',weights_only=False);m.core.load_state_dict(ck['model'])
cfg=dict(type='dino_utae',width=48,partial=True)
torch.save(dict(model=m.trained_state_dict(),config=cfg,step=0,args={'core':'weights/utae_ssl_semi3_s8000.pt'}),'weights/dino_utae_init.pt')
print('trainable parameters',sum(p.numel() for p in m.parameters() if p.requires_grad),flush=True)
torch.set_num_threads(4);m=m.to('cuda:0').eval();meta=json.load(open('/app/data/train/inputs/metadata.json'))['10187']
x=prepare_raw(np.load('/app/data/train/inputs/S2_10187.npy'))[:24,:,:64,:64]
x=torch.from_numpy(x.astype(np.float32))[None].to('cuda:0');dates=torch.tensor([[(datetime.strptime(str(d),'%Y%m%d')-datetime(2018,9,1)).days for d in meta['dates'][:24]]],device='cuda:0',dtype=torch.float32)
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
 p=m(x,dates);q=m.core(x,dates)
print('output',p.shape,'finite',bool(p.isfinite().all()),'initial max delta',(p-q).abs().max().item(),flush=True)
