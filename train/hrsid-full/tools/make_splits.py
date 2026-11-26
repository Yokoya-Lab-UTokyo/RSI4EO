"""Scene-level split of the HRSID training annotations.

usage: python3 make_splits.py [ANNOTATIONS] [OUT_DIR]
defaults: /app/data/train/annotations.json and ./splits

Writes train.json (training scenes), val.json (eleven held-out training scenes,
used as a local holdout for checkpoint tracking) and full.json (all training
images). All three are subsets of the supplied training annotations.
"""
import json
import sys
from pathlib import Path

annotations = sys.argv[1] if len(sys.argv) > 1 else '/app/data/train/annotations.json'
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'splits')
out.mkdir(parents=True, exist_ok=True)
d = json.load(open(annotations))
# Whole-scene split, including sparse open water and crowded harbors.
val = {'P0004', 'P0013', 'P0026', 'P0038', 'P0052', 'P0063', 'P0074', 'P0087', 'P0102', 'P0114', 'P0123'}
for label in ['train', 'val', 'full']:
    ims = [i for i in d['images'] if label == 'full' or ((i['file_name'].split('_')[0] in val) == (label == 'val'))]
    ids = {i['id'] for i in ims}
    sub = {**d, 'images': ims, 'annotations': [a for a in d['annotations'] if a['image_id'] in ids]}
    (out / f'{label}.json').write_text(json.dumps(sub))
    print(label, len(ims), len(sub['annotations']))
