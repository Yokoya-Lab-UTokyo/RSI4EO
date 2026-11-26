"""Batch complete, variable-length seasons using explicitly masked padding."""
import torch

def collate_series(samples):
    length=max(len(s[0]) for s in samples)
    xs=[];ds=[];ys=[]
    for x,d,y in samples:
        xx=x.new_zeros((length,*x.shape[1:]));xx[:len(x)]=x
        dd=d.new_full((length,),-10000.);dd[:len(d)]=d
        xs.append(xx);ds.append(dd);ys.append(y)
    return torch.stack(xs),torch.stack(ds),torch.stack(ys)
