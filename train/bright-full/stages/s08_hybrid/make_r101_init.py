"""Deepen the DINOv2/R50 model to R101; the added residual blocks start as identities."""
import os
import torch,json
from net import BrightNet
torch.set_num_threads(3)
torch.manual_seed(int(os.environ.get('TRAIN_SEED','20261124')))
source=torch.load('weights/checked_dino2_4k.pt',map_location='cpu',weights_only=False,mmap=True)
config=dict(source['config'],kind='r101',train_dino=6)
model=BrightNet(**config,pretrained=True)
state=model.state_dict()
for key,value in source['model'].items():
 assert key in state and state[key].shape==value.shape,key
 state[key].copy_(value)
model.load_state_dict(state,strict=True)
with torch.no_grad():
 for encoder in [model.opt,model.sar]:
  for block in list(encoder.stages[2])[6:]:
   block.bn3.weight.zero_();block.bn3.bias.zero_()
torch.save(dict(model=model.state_dict(),config=config,source='weights/checked_dino2_4k.pt'), 'weights/r101_dino2_init.pt')
print(json.dumps(config),flush=True)
print('Saved deeper model with identity-initialized additional residual blocks.',flush=True)
