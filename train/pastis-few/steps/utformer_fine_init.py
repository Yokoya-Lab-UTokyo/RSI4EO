# Stage utformer_fine_init of tools/stages.py.
import torch
from networks import build_model
ck=torch.load('weights/utformer96_semi6.pt',map_location='cpu',weights_only=False)
base=build_model(ck['config']).eval();base.load_state_dict(ck['model'])
cfg=dict(ck['config'],type='utformer_fine');m=build_model(cfg).eval()
loaded=m.load_state_dict(ck['model'],strict=False)
assert all(k.startswith('fine_') for k in loaded.missing_keys) and not loaded.unexpected_keys
x=torch.randn(1,4,14,32,32);d=torch.tensor([[15.,99.,201.,355.]])
with torch.no_grad():
    a=base(x,d);b=m(x,d)
    assert torch.allclose(a,b,atol=1e-5), (a-b).abs().max()
    pad=m(torch.cat([x,torch.zeros_like(x[:,:1])],1),torch.cat([d,torch.full_like(d[:,:1],-10000)],1))
    assert torch.allclose(b,pad,atol=1e-4), (b-pad).abs().max()
torch.save(dict(config=cfg,model=m.state_dict(),step=0),'weights/utformer_fine_init.pt')
print('Fine temporal context preserves the trained model at initialization and masks padded dates.')
