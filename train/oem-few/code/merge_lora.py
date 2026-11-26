"""Merge learned low-rank updates into the transformer for full fine-tuning."""
import argparse
from pathlib import Path
import torch
from torch import nn
from oem_model import LoRALinear,load_model

ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('output');args=ap.parse_args()
torch.set_num_threads(6)
model=load_model(args.source,device='cpu')
for name,module in list(model.named_modules()):
    if isinstance(module,LoRALinear):
        merged=nn.Linear(module.base.in_features,module.base.out_features,bias=module.base.bias is not None)
        with torch.no_grad():
            merged.weight.copy_(module.base.weight+module.b@module.a)
            if module.base.bias is not None: merged.bias.copy_(module.base.bias)
        parent,attribute=name.rsplit('.',1)
        setattr(model.get_submodule(parent),attribute,merged)
config=dict(model.config);config.update(adaptation='last',adapt_from=0)
Path(args.output).parent.mkdir(parents=True,exist_ok=True)
torch.save({'config':config,'model':model.state_dict(),'source':args.source},args.output)
print('Merged checkpoint:',args.output)
