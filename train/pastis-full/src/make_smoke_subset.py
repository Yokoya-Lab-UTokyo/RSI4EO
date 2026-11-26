"""Build a small training subset (symbolic links plus filtered metadata) for the pipeline test.

usage: make_smoke_subset.py <source_train_dir> <dest_train_dir> [per_tile]
Picks `per_tile` series from each Sentinel-2 tile, greedily covering as many classes as
possible, so that every caching, training and assembly step runs on the same code as the
full run but on a few series only.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
per_tile = int(sys.argv[3]) if len(sys.argv) > 3 else 8
meta = json.load(open(src / 'inputs/metadata.json'))
present = {}
for pid in sorted(meta):
    y = np.array(Image.open(src / 'labels' / f'{pid}.png'))
    present[pid] = set(np.flatnonzero(np.bincount(y.ravel(), minlength=20)[:19] > 64).tolist())
chosen = []
for tile in sorted({v['tile'] for v in meta.values()}):
    pool = [pid for pid in sorted(meta) if meta[pid]['tile'] == tile]
    covered = set()
    for _ in range(min(per_tile, len(pool))):
        best = max(pool, key=lambda pid: (len(present[pid] - covered), -pool.index(pid)))
        chosen.append(best); covered |= present[best]; pool.remove(best)
(dst / 'inputs').mkdir(parents=True, exist_ok=True)
(dst / 'labels').mkdir(parents=True, exist_ok=True)
for pid in chosen:
    for a, b in [(src / 'inputs' / f'S2_{pid}.npy', dst / 'inputs' / f'S2_{pid}.npy'),
                 (src / 'labels' / f'{pid}.png', dst / 'labels' / f'{pid}.png')]:
        if not b.exists():
            os.symlink(a, b)
json.dump({pid: meta[pid] for pid in chosen}, open(dst / 'inputs/metadata.json', 'w'))
classes = set().union(*(present[pid] for pid in chosen))
print(len(chosen), 'series;', len(classes), 'classes present:', sorted(classes))
