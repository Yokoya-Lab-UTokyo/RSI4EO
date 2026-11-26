"""Lovasz-Softmax/Jaccard extension (Berman et al., reference implementation MIT)."""
import torch

def lovasz_softmax(probs,labels):
    # All supplied classes are eligible; absent minibatch classes have zero weight.
    p=probs.permute(1,0,2,3).flatten(1)
    y=labels.flatten()
    fg=(y[None,:]==torch.arange(probs.shape[1],device=y.device)[:,None]).float()
    errors=(fg-p).abs()
    sorted_errors,order=errors.sort(dim=1,descending=True)
    sorted_fg=fg.gather(1,order)
    total=fg.sum(1,keepdim=True)
    intersection=total-sorted_fg.cumsum(1)
    union=total+(1-sorted_fg).cumsum(1)
    jaccard=1-intersection/union.clamp_min(1)
    gradient=torch.cat([jaccard[:,:1],jaccard[:,1:]-jaccard[:,:-1]],1)
    present=(total[:,0]>0).float()
    return (((sorted_errors*gradient).sum(1))*present).sum()/present.sum().clamp_min(1)
