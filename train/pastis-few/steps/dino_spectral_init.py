# Stage dino_spectral_init of tools/stages.py.
import torch
from networks import build_model
ck=torch.load('weights/dino_utae4.pt',map_location='cpu',weights_only=False)
cfg=dict(ck['config'],train_blocks=12,adapter=True)
m=build_model(cfg)
r=m.load_state_dict(ck['model'],strict=False)
print('Unexpected keys',r.unexpected_keys)
print('Trainable parameters',sum(p.numel() for p in m.parameters() if p.requires_grad))
torch.save(dict(model=m.trained_state_dict(),config=cfg,step=0),'weights/dino_spectral_init.pt')
