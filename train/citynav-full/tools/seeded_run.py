"""Run one training stage with fixed random seeds.

Usage: python seeded_run.py STAGE_DIR SCRIPT [ARGS...]

The stage directory holds the exact code of that stage; it is put first on
sys.path so the script imports its own sibling modules. Python, NumPy and
PyTorch (CPU and CUDA) are seeded with TRAIN_SEED (default 20261124) before
the script starts; scripts that set their own seeds keep them. cuDNN runs in
deterministic mode.

With SMOKE_TEST=1 every DataLoader sees only the first SMOKE_TEST_ITEMS
items of its dataset (default 48). This is only for checking that the whole
chain runs end to end.
"""
import os
import random
import runpy
import sys

SEED = int(os.environ.get('TRAIN_SEED', '20261124'))

stage = os.path.abspath(sys.argv[1])
script = os.path.join(stage, sys.argv[2])
sys.path.insert(0, stage)
sys.argv = [script] + sys.argv[3:]

random.seed(SEED)
os.environ.setdefault('PYTHONHASHSEED', str(SEED))
import numpy as np  # noqa: E402

np.random.seed(SEED)
import torch  # noqa: E402

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if os.environ.get('SMOKE_TEST') == '1':
    import torch.utils.data as tud

    class _Head(tud.Dataset):
        """First n items of a dataset; attribute reads and writes go to the wrapped dataset."""

        def __init__(self, base, n):
            object.__setattr__(self, '_base', base)
            object.__setattr__(self, '_n', n)

        def __len__(self):
            return self._n

        def __getitem__(self, i):
            return self._base[i]

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, '_base'), name)

        def __setattr__(self, name, value):
            setattr(self._base, name, value)

    _init = tud.DataLoader.__init__
    _items = int(os.environ.get('SMOKE_TEST_ITEMS', '48'))

    def _smoke_init(self, dataset, *args, **kwargs):
        if hasattr(dataset, '__len__') and len(dataset) > _items:
            dataset = _Head(dataset, _items)
        _init(self, dataset, *args, **kwargs)

    tud.DataLoader.__init__ = _smoke_init

print(f'[stage] {os.path.basename(stage)}/{os.path.basename(script)} seed={SEED} smoke={os.environ.get("SMOKE_TEST", "0")} args={sys.argv[1:]}', flush=True)
runpy.run_path(script, run_name='__main__')
