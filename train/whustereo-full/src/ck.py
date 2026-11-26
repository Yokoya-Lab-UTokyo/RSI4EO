"""Small checkpoint and cache helpers used by train.sh.

  ck.py strip SRC DST      copy a checkpoint without its EMA state (torch.load, pop 'ema', torch.save)
  ck.py step PATH          print the 'step' stored in a checkpoint
  ck.py reuse SRC DST      hard-link a directory of per-image training predictions (one file per label)
"""
import os, sys, uuid
from pathlib import Path

def strip(src, dst):
    import torch
    ck = torch.load(src, map_location='cpu', weights_only=False); ck.pop('ema', None)
    tmp = f'{dst}.{uuid.uuid4().hex}.tmp'; torch.save(ck, tmp); os.replace(tmp, dst)
    print('fixed', dst, 'from', src, 'step', ck.get('step'), flush=True)

def step(path):
    import torch
    print(torch.load(path, map_location='cpu', weights_only=False).get('step'))

def reuse(source, destination):
    source, destination = Path(source), Path(destination); destination.mkdir(parents=True, exist_ok=True)
    expected = {p.name for p in Path('/app/data/train/labels').glob('*.tif')}
    assert {p.name for p in source.glob('*.tif')} == expected, source
    for name in sorted(expected):
        target = destination / name
        if not target.exists(): os.link(source / name, target)
        elif not os.path.samefile(source / name, target): raise RuntimeError('unexpected existing file ' + str(target))
    print('reused training predictions', source, destination, flush=True)

if __name__ == '__main__':
    {'strip': strip, 'step': step, 'reuse': reuse}[sys.argv[1]](*sys.argv[2:])
