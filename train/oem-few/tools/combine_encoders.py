"""Copy encoder weights from trained checkpoints into another trained checkpoint.

Usage: combine_encoders.py <output> <base checkpoint> <source checkpoint>:<target prefix> [...]
Every 'encoder.*' tensor of a source replaces '<target prefix>*' in the base.
"""
import sys

import torch

output, base = sys.argv[1], sys.argv[2]
payload = torch.load(base, map_location='cpu', weights_only=False)
for item in sys.argv[3:]:
    source, prefix = item.rsplit(':', 1)
    single = torch.load(source, map_location='cpu', weights_only=False)
    for key, value in single['model'].items():
        if key.startswith('encoder.'):
            payload['model'][prefix + key[len('encoder.'):]] = value
torch.save(payload, output)
print('Saved', output)
