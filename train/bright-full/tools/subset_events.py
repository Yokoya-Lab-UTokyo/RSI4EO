"""Metadata restricted to the Mexico, Ukraine and Libya training pairs."""
import json
from pathlib import Path
m=json.load(open('train_meta_geo.json'));events={'mexico-hurricane','ukraine-conflict','libya-flood'}
m['samples']=[r for r in m['samples'] if r['name'].rsplit('_',1)[0] in events]
Path('train_meta_damage_regions.json').write_text(json.dumps(m))
print('Specialist training pairs:',len(m['samples']))
