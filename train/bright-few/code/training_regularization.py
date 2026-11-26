"""Training-only modality regularization; checkpoints use the normal architecture."""
import torch


def install_optical_dropout(model, probability):
    state = {'keep': None}

    def prepare(module, inputs):
        if module.training:
            x = inputs[0]
            state['keep'] = (torch.rand(len(x), 1, 1, 1, device=x.device) >= probability).to(x.dtype) / (1-probability)

    def drop_pyramid(module, inputs, outputs):
        if not module.training:
            return outputs
        # The fine optical stem remains available for footprint boundaries.
        return [outputs[0]] + [value * state['keep'] for value in outputs[1:]]

    def drop_projected(module, inputs, output):
        return output * state['keep'] if module.training else output

    model.register_forward_pre_hook(prepare)
    model.opt.register_forward_hook(drop_pyramid)
    for projection in model.dproj:
        projection.register_forward_hook(drop_projected)
