"""Region classifier initialised from the trained optical/SAR encoders of checked_geo.pt."""
import os
import torch
from roi_model import RegionClassifier
torch.set_num_threads(3)
torch.manual_seed(int(os.environ.get('TRAIN_SEED','20261124')))
c=torch.load('weights/checked_geo.pt',map_location='cpu',weights_only=False,mmap=True)
m=RegionClassifier(train_dino=6,pretrained=False,sar_norm=False,fusion=True)
state=m.state_dict();transferred=0
for name,value in c['model'].items():
 key='opt.'+name[5:] if name.startswith('dino.') else name if name.startswith('sar.') else None
 if key in state and value.shape==state[key].shape:state[key]=value;transferred+=1
m.load_state_dict(state)
torch.save({'model':m.state_dict(),'config':m.config,'step':0,'source':'checked_geo.pt'},'weights/roi_fusion_init.pt')
print('Transferred',transferred,'backbone tensors; saved trained-encoder fusion initialization',flush=True)
