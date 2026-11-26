"""Lovasz extension of the multiclass Jaccard loss, ignoring void pixels."""
import torch


def lovasz_softmax(logits, labels, ignore=19):
    prob=logits.float().softmax(1).permute(0,2,3,1).reshape(-1,logits.shape[1])
    target=labels.reshape(-1)
    valid=target!=ignore
    prob,target=prob[valid],target[valid]
    losses=[]
    for c in range(logits.shape[1]):
        foreground=(target==c).float()
        if not foreground.any():continue
        errors=(foreground-prob[:,c]).abs()
        errors,order=errors.sort(descending=True)
        foreground=foreground[order]
        total=foreground.sum()
        intersection=total-foreground.cumsum(0)
        union=total+(1-foreground).cumsum(0)
        gradient=1-intersection/union.clamp_min(1)
        gradient=torch.cat([gradient[:1],gradient[1:]-gradient[:-1]])
        losses.append((errors*gradient).sum())
    return torch.stack(losses).mean() if losses else logits.sum()*0
