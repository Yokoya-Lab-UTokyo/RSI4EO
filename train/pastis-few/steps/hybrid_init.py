# Stage hybrid_init of tools/stages.py.
import torch
from networks import build_model
cfg=dict(type='hybrid_tae',width=48,pixel_width=32,heads=32)
m=build_model(cfg)
m.core.load_state_dict(torch.load('weights/utae_ssl4_bal.pt',map_location='cpu',weights_only=False)['model'])
m.detail.load_state_dict(torch.load('weights/pixeltae32_semi4_s5000.pt',map_location='cpu',weights_only=False)['model'])
torch.save(dict(model=m.state_dict(),config=cfg,step=0),'weights/hybrid_init.pt')
print('Hybrid initialized',sum(p.numel() for p in m.parameters()))
