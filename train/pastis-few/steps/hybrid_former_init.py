# Stage hybrid_former_init of tools/stages.py.
import torch
from networks import build_model
cfg=dict(type='hybrid_former',width=96,pixel_width=32,heads=32,quality_version=2)
m=build_model(cfg).eval()
m.core.load_state_dict(torch.load('weights/utformer96_semi6.pt',map_location='cpu',weights_only=False)['model'])
m.detail.load_state_dict(torch.load('weights/pixeltae32_mix4_s5000.pt',map_location='cpu',weights_only=False)['model'])
x=torch.randn(1,3,14,32,32);d=torch.tensor([[50.,150.,250.]])
with torch.no_grad():assert torch.equal(m(x,d),m.core(x,d))
torch.save(dict(config=cfg,model=m.state_dict(),step=0),'weights/hybrid_former_init.pt')
print('Hybrid transformer initialized to the selected model exactly.')
