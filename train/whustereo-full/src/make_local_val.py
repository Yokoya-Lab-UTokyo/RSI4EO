"""Fixed 60-pair local hold-out drawn from the provided training labels (stratified by city,
numpy seed 2026). Written to local_val.json in the working directory. With SMOKE_TEST=1 the
per-city counts are reduced so that the small smoke subset can be split the same way."""
import glob, os, json
from collections import defaultdict
import numpy as np

smoke = os.environ.get('SMOKE_TEST', '0') == '1'
cities = json.load(open('/app/data/train/cities.json')); groups = defaultdict(list)
for f in sorted(glob.glob('/app/data/train/labels/*.tif')): groups[cities[os.path.basename(f)[:-4]]].append(f)
rng = np.random.default_rng(2026)
ids = []
for k, fs in groups.items():
    take = 2 if k == 'Shaoguan' else (10 if k == 'Kunming' else (20 if k == 'Yingde' else 28))
    if smoke: take = min(take, max(1, len(fs) // 4))
    ids += list(rng.choice([os.path.basename(f)[:-4] for f in fs], take, replace=False))
json.dump(sorted(ids), open('local_val.json', 'w'), indent=2)
print('local hold-out', len(ids), flush=True)
