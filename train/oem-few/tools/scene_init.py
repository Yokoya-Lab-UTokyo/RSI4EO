"""Turn a trained DINOv2 model into the whole-image-context variant (dinov2_scene).

Usage: scene_init.py <source checkpoint> <output>
The decoder projections get a second input block for the context features, initialised as
0.8 / 0.2 of the trained projection.
"""
import sys

import torch

source, output = sys.argv[1], sys.argv[2]
p = torch.load(source, map_location='cpu', weights_only=False)
p['config']['backbone'] = 'dinov2_scene'
for i in range(4):
    k = f'decoder.proj.{i}.0.weight'
    w = p['model'][k]
    p['model'][k] = torch.cat([w * .8, w * .2], 1)
p['source'] = source
torch.save(p, output)
print('Initialized scene features from the trained DINOv2 model.')
