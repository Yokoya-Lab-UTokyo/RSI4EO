"""Expand shared-frame and shared-decoder channels while preserving their layouts."""
import torch
from torch import nn
from simvp_model import SimNowcaster, HistoryAttention
from multiscale_attention import SpatialTransformer
from wide_model import WideSpatialTransformer


class WideSimNowcaster(SimNowcaster):
    def __init__(self, width=32, factor=2, history_attention=0, **unused):
        super().__init__(width=width, history_attention=0)
        self.factor = factor
        self.base_width = width
        self.expansion_maps = {}

        def repeat(size, groups=1):
            assert size % groups == 0
            n = size // groups
            return torch.cat([torch.arange(n).repeat(factor) + g * n for g in range(groups)])

        def conv_maps(path, module):
            inputs, outputs = repeat(module.in_channels), repeat(module.out_channels)
            if path == 'frame_stem.0':
                inputs = torch.arange(4)
            elif path == 'stem.0':
                observed = 13 * width * 2
                inputs = torch.cat((repeat(observed, 13), torch.arange(module.in_channels - observed) + observed))
            elif path in ('head', 'flowhead'):
                outputs = torch.arange(module.out_channels)
            elif path == 'project':
                outputs = repeat(module.out_channels, 12 * 4)
            elif path == 'expand':
                inputs = repeat(module.in_channels, 4)
            elif path.startswith('temporal.'):
                if module.in_channels == width * 2:
                    inputs = repeat(module.in_channels, 4)
                if module.out_channels == width * 2:
                    outputs = repeat(module.out_channels, 4)
            elif path in ('refine.0.conv1', 'refine.0.skip'):
                inputs = torch.cat((repeat(width), repeat(width) + width, torch.tensor([width * 2])))
            elif path.startswith('up.') and (path.endswith('.0.conv1') or path.endswith('.0.skip')):
                channels = [width * m for m in [4, 8, 12, 16]]
                level = 2 - int(path.split('.')[1])
                high, low = channels[level + 1], channels[level]
                inputs = torch.cat((repeat(high), repeat(low) + high))
            if path.endswith('.qkv'):
                outputs = repeat(module.out_channels, 3)
            return inputs, outputs

        def expand(module, prefix=''):
            for name, child in list(module.named_children()):
                path = prefix + '.' + name if prefix else name
                if isinstance(child, nn.Conv2d):
                    inputs, outputs = conv_maps(path, child)
                    depthwise = child.groups == child.in_channels == child.out_channels
                    assert child.groups == 1 or depthwise
                    groups = len(inputs) if depthwise else 1
                    replacement = nn.Conv2d(len(inputs), len(outputs), child.kernel_size, child.stride,
                                            child.padding, child.dilation, groups, child.bias is not None,
                                            child.padding_mode)
                    setattr(module, name, replacement)
                    self.expansion_maps[path + '.weight'] = (outputs, torch.arange(1) if depthwise else inputs)
                    if child.bias is not None:
                        self.expansion_maps[path + '.bias'] = outputs
                elif isinstance(child, nn.GroupNorm):
                    index = repeat(child.num_channels, 4 if path.startswith('temporal.') else 1)
                    replacement = nn.GroupNorm(child.num_groups * factor, len(index), child.eps, child.affine)
                    setattr(module, name, replacement)
                    if child.affine:
                        self.expansion_maps[path + '.weight'] = index
                        self.expansion_maps[path + '.bias'] = index
                else:
                    expand(child, path)
                    if isinstance(child, SpatialTransformer):
                        child.__class__ = WideSpatialTransformer
                        child.position_factor = factor
                        child.heads *= factor
                        for field in ('gamma1', 'gamma2', 'pos_gain'):
                            value = getattr(child, field)
                            if value is not None:
                                index = repeat(len(value))
                                setattr(child, field, nn.Parameter(value.detach()[index]))
                                self.expansion_maps[path + '.' + field] = index

        expand(self)
        time_index = repeat(width * 2, 4)
        self.time = nn.Parameter(self.time.detach()[:, time_index])
        self.expansion_maps['time'] = (torch.arange(12), time_index)
        self.width = width * factor
        if history_attention:
            self.history_attention = HistoryAttention(self.width * 2, history_attention)
            self.history_project = nn.Conv2d(13 * self.width * 2, self.width * 4, 1)
            nn.init.zeros_(self.history_project.weight)
            nn.init.zeros_(self.history_project.bias)
        self.config = {'architecture': 'wide_simvp', 'width': width, 'factor': factor,
                       'history_attention': history_attention}


def expanded_sim_state_dict(old, model, noise=.5):
    result = {}
    for key, target in model.state_dict().items():
        if key not in old and key.startswith('history_'):
            result[key] = target.detach().cpu().clone()
            continue
        value = old[key]
        mapping = model.expansion_maps.get(key)
        if mapping is None:
            assert value.shape == target.shape, (key, value.shape, target.shape)
            result[key] = value.clone()
            continue
        if isinstance(mapping, tuple):
            outputs, inputs = mapping
            if value.ndim == 2:
                value = value[outputs][:, inputs]
            else:
                old_inputs = value.shape[1]
                counts = torch.bincount(inputs, minlength=old_inputs).to(value.dtype)
                value = value[outputs][:, inputs] / counts[inputs][None, :, None, None]
                if noise and len(inputs) > old_inputs:
                    perturbation = torch.randn_like(value) * (value.std() * noise)
                    average = torch.zeros(value.shape[0], old_inputs, *value.shape[2:], dtype=value.dtype)
                    average.index_add_(1, inputs, perturbation)
                    perturbation -= average[:, inputs] / counts[inputs][None, :, None, None]
                    value += perturbation
        else:
            value = value[mapping]
        assert value.shape == target.shape, (key, value.shape, target.shape)
        result[key] = value
    return result
