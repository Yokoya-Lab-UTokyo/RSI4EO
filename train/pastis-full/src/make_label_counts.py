"""Per-series class pixel counts of the training labels (used for class weights and patch sampling)."""
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

paths = sorted((Path(os.environ.get('PASTIS_TRAIN', '/app/data/train')) / 'labels').glob('*.png'))
counts = np.zeros(20, dtype=np.int64)
occurs = np.zeros(20, dtype=np.int64)
per = {}
for p in paths:
    y = np.array(Image.open(p))
    c = np.bincount(y.ravel(), minlength=20)
    counts += c
    occurs += (c > 0)
    per[p.stem] = c.tolist()
print('class pixel counts', counts.tolist())
print('patch counts', occurs.tolist())
print('fractions', np.round(counts / counts.sum(), 5).tolist())
Path('experiments').mkdir(exist_ok=True)
json.dump(per, open('experiments/label_counts.json', 'w'))
