"""Swin optical branch from checked_swin_all2k.pt with the VMamba SAR branch of checked_mamba8k.pt."""
import torch
from net import BrightNet
torch.set_num_threads(3)
a=torch.load('weights/checked_swin_all2k.pt',map_location='cpu',weights_only=False,mmap=True)
b=torch.load('weights/checked_mamba8k.pt',map_location='cpu',weights_only=False,mmap=True)
c=dict(a['config'],sar_kind='vmamba',train_dino=6)
m=BrightNet(**c,pretrained=False);state=m.state_dict()
for key in state:
 source=b['model'] if key.startswith('sar.') else a['model']
 assert state[key].shape==source[key].shape,key
 state[key].copy_(source[key])
m.load_state_dict(state,strict=True)
torch.save(dict(model=m.state_dict(),config=c,sources=['weights/checked_swin_all2k.pt','weights/checked_mamba8k.pt']), 'weights/hybrid_swinbase_init.pt')
print('Saved Swin-based hybrid initialization',flush=True)
