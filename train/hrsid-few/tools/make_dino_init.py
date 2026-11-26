"""Initialise the two-branch (ResNet-50 + DINOv3) detector from a ResNet-50 detector checkpoint.

usage: python3 make_dino_init.py SRC.pt DST.pt
The ResNet-50 backbone weights move under backbone.local.*; everything else is kept.
"""
import sys

import torch

src, dst = sys.argv[1:3]
ck = torch.load(src, map_location='cpu', weights_only=False)
ck['model'] = {k.replace('backbone.', 'backbone.local.', 1) if k.startswith('backbone.') else k: v
               for k, v in ck['model'].items()}
torch.save(ck, dst)
