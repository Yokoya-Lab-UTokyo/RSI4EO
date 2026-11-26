"""Add initially inactive fine temporal context to a trained coarse encoder."""
import argparse
import torch
from networks import build_model

ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('output')
ap.add_argument('--device',default='cuda:1');args=ap.parse_args()
torch.set_num_threads(2)
checkpoint=torch.load(args.source,map_location='cpu',weights_only=False)
assert checkpoint['config']['type']=='utformer'
configuration=dict(checkpoint['config'],type='utformer_fine')
model=build_model(configuration)
loaded=model.load_state_dict(checkpoint['model'],strict=False)
assert not loaded.unexpected_keys
assert all(key.startswith('fine_') for key in loaded.missing_keys)
base=build_model(checkpoint['config']);base.load_state_dict(checkpoint['model'])
model.eval().to(args.device);base.eval().to(args.device)
x=torch.randn(1,8,14,32,32,device=args.device)
dates=torch.linspace(0,390,8,device=args.device)[None]
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    actual=model(x,dates);expected=base(x,dates)
torch.testing.assert_close(actual,expected,rtol=.002,atol=.002)
torch.save(dict(model=model.cpu().state_dict(),config=configuration,step=0,
                initialization=args.source),args.output)
print('Fine temporal context initialized; prediction preservation verified',flush=True)
