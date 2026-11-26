"""Quick-check mode only: replace the probability maps of a labelling pass by one-hot maps made from
the labelled pairs (cycled over all unlabelled pairs), so that the cache has its full shape and the
building-level targets are not empty after a two-step teacher.

Usage: fill_missing.py <prediction dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
names = json.load(open('/app/cache/names.json'))
assert any(out.glob('*_probs.png')), 'no probability maps written'
labels = sorted(Path('/app/data/train/labels').glob('*.tif'))
maps = []
for p in labels:
    y = np.asarray(Image.open(p)).astype(np.int64)
    maps.append(Image.fromarray((np.eye(4, dtype=np.uint8)[y] * 255), 'RGBA'))
for i, n in enumerate(names):
    maps[i % len(maps)].save(out / f'{n}_probs.png', compress_level=1)
print('wrote', len(names), 'maps from', len(maps), 'labelled pairs')
