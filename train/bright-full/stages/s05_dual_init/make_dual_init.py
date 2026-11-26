"""Add a pretrained SAR DINOv3 branch to the geographic R34 model (dual_dino_init.pt)."""
import os
import torch
from net import BrightNet
torch.set_num_threads(3)
torch.manual_seed(int(os.environ.get('TRAIN_SEED','20261124')))
c=torch.load('weights/checked_geo.pt',map_location='cpu',weights_only=False,mmap=True)
config=dict(c['config']);config.update(sar_dino=12,train_dino=6,sar_norm=True)
m=BrightNet(**config,pretrained=True)
r=m.load_state_dict(c['model'],strict=False)
print('New branch keys',len(r.missing_keys),'unexpected',r.unexpected_keys,flush=True)
c.update(model=m.state_dict(),config=m.config,step=0)
torch.save(c,'weights/dual_dino_init.pt')
print('Saved dual DINO initialization',flush=True)
# Residual gain of the SAR branch starts at 0.1.
p='weights/dual_dino_init.pt';c=torch.load(p,map_location='cpu',weights_only=False,mmap=True);c['model']['sdgain']=torch.full((2,),.1);torch.save(c,p+'.tmp');os.replace(p+'.tmp',p)
