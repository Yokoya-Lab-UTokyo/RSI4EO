"""Reuse identical frozen DINO optical computations across ensemble members."""
import hashlib
from collections import Counter
import torch

class DinoPrefixCache:
    def __init__(self,depth=12):
        self.depth=depth;self.key=None;self.values={};self.models=[]
        self.enabled=True;self.hits=0;self.misses=0

    def register(self,model,state):
        if model.dino is None or model.dino_version!=3:return
        prefixes=tuple(f'dino.model.layer.{i}.' for i in range(self.depth))
        digest=hashlib.blake2b(digest_size=20)
        for name in sorted(state):
            if name.startswith(prefixes+('dino.embeddings.',)) or name in ['sat_mean','sat_std']:
                value=state[name].detach().cpu().contiguous()
                digest.update(name.encode());digest.update(str(tuple(value.shape)).encode())
                digest.update(memoryview(value.numpy()).cast('B'))
        self.models.append((model,digest.hexdigest()))

    def finalize(self):
        counts=Counter(group for _,group in self.models)
        attached=0
        for model,group in self.models:
            if counts[group]<2:continue
            model._prefix_cache=self;attached+=1
            for index,layer in enumerate(model.dino.model.layer[:self.depth]):
                original=layer.forward
                def cached(*args,_original=original,_layer=layer,_index=index,_group=group,**kwargs):
                    if not self.enabled or self.key is None or _layer.training or torch.is_grad_enabled():
                        return _original(*args,**kwargs)
                    hidden=args[0] if args else kwargs['hidden_states']
                    key=(_group,_index,self.key,tuple(hidden.shape),hidden.dtype,hidden.device.index)
                    if key in self.values:
                        self.hits+=1;return self.values[key]
                    result=_original(*args,**kwargs);self.values[key]=result;self.misses+=1
                    return result
                layer.forward=cached
        return attached

    def clear(self):
        self.values.clear();self.key=None;self.hits=0;self.misses=0
