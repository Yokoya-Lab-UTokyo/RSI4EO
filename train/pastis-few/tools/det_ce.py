"""Deterministic drop-in for torch.nn.functional.cross_entropy with class-index targets.

Under torch.use_deterministic_algorithms(True) the CUDA kernel
behind F.cross_entropy on (N, C, H, W) inputs (nll_loss2d forward) has no deterministic
implementation. This writes the same loss with element-wise ops and plain reductions only:
log_softmax, a one-hot mask (no gather / scatter_add in forward or backward), multiply, sum.

Semantics follow PyTorch (aten cross_entropy_loss_label_smoothing / nll_loss), for
target = class indices:
    lp       = log_softmax(input, dim=1)
    valid_i  = target_i != ignore_index
    nll_i    = -w[y_i] * lp[i, y_i]                       (0 where ignored)
    smooth_i = -sum_c w[c] * lp[i, c]                     (0 where ignored; w = 1 if weight is None)
    mean:  (1-eps) * sum(nll) / sum_valid(w[y_i])  +  eps/C * sum(smooth) / sum_valid(w[y_i])
           (without weight the divisor is the number of valid elements; 0/0 -> nan, as in PyTorch)
    sum:   (1-eps) * sum(nll) + eps/C * sum(smooth)
    none:  (1-eps) * nll_i + eps/C * smooth_i
Probability ("soft") targets are passed through to the PyTorch function unchanged.

Use: boot.py sets torch.nn.functional.cross_entropy = det_cross_entropy before the training script
runs (the scripts call F.cross_entropy at call time; nn.CrossEntropyLoss calls it too), so the
training code itself is not edited.
"""
import torch
import torch.nn.functional as F

_original = F.cross_entropy


def det_cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None,
                      reduction='mean', label_smoothing=0.0):
    if size_average is not None or reduce is not None or target.is_floating_point():
        return _original(input, target, weight=weight, size_average=size_average, ignore_index=ignore_index,
                         reduce=reduce, reduction=reduction, label_smoothing=label_smoothing)
    c = input.shape[1] if input.dim() > 1 else input.shape[0]
    if input.dim() == 1:                                   # single sample (C,) with scalar target
        input, target = input[None], target[None]
    lp = F.log_softmax(input, dim=1)
    valid = target != ignore_index
    safe = torch.where(valid, target, torch.zeros_like(target))
    onehot = F.one_hot(safe, c).movedim(-1, 1).to(lp.dtype)          # (N, C, ...)
    vmask = valid.to(lp.dtype)
    if weight is not None:
        wshape = [1, c] + [1] * (lp.dim() - 2)
        wv = weight.to(lp.dtype).reshape(wshape)
        w_y = (onehot * wv).sum(1) * vmask                            # w[y_i], 0 where ignored
        smooth = -(lp * wv).sum(1) * vmask
    else:
        w_y = vmask
        smooth = -lp.sum(1) * vmask
    nll = -(lp * onehot).sum(1) * w_y
    eps = float(label_smoothing)
    if reduction == 'none':
        out = nll if eps == 0 else (1 - eps) * nll + (eps / c) * smooth
        return out if target.dim() > 0 else out[0]
    if reduction == 'sum':
        return nll.sum() if eps == 0 else (1 - eps) * nll.sum() + (eps / c) * smooth.sum()
    if reduction != 'mean':
        raise ValueError(reduction)
    denom = w_y.sum()
    if eps == 0:
        return nll.sum() / denom
    return (1 - eps) * nll.sum() / denom + (eps / c) * smooth.sum() / denom
