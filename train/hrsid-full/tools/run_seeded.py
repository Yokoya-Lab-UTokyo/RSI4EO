"""Run a Python training script with fixed seeds and deterministic cuDNN.

usage: python3 run_seeded.py SCRIPT [ARGS...]

The script runs unchanged as __main__ with its own directory first on sys.path.
Before it starts, this wrapper
  * seeds Python `random`, NumPy's global generator and PyTorch with TRAIN_SEED
    (scripts that set their own seeds override this);
  * makes every unseeded `numpy.random.default_rng()` call deterministic. The
    seed is derived from TRAIN_SEED, `torch.initial_seed()` (which PyTorch sets
    per DataLoader worker) and a per-process call counter;
  * when CUDNN_DETERMINISTIC=1, pins cudnn.deterministic=True and
    cudnn.benchmark=False, ignoring later assignments by the script.
"""
import itertools
import os
import random
import runpy
import sys

import numpy as np

SEED = int(os.environ.get('TRAIN_SEED', '20261124'))
_default_rng = np.random.default_rng
_calls = itertools.count()


def _seeded_default_rng(seed=None):
    if seed is None:
        import torch
        seed = np.random.SeedSequence([SEED, int(torch.initial_seed()), next(_calls)])
    return _default_rng(seed)


def _pin_cudnn():
    import torch
    import torch.backends.cudnn as cudnn

    class PinnedCudnn(type(cudnn)):
        @property
        def benchmark(self):
            return False

        @benchmark.setter
        def benchmark(self, value):
            torch._C._set_cudnn_benchmark(False)

        @property
        def deterministic(self):
            return True

        @deterministic.setter
        def deterministic(self, value):
            torch._C._set_cudnn_deterministic(True)

    cudnn.__class__ = PinnedCudnn
    torch._C._set_cudnn_benchmark(False)
    torch._C._set_cudnn_deterministic(True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    random.seed(SEED)
    np.random.seed(SEED % 2**32)
    np.random.default_rng = _seeded_default_rng
    import torch
    torch.manual_seed(SEED)
    if os.environ.get('CUDNN_DETERMINISTIC', '1') == '1':
        _pin_cudnn()
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path[0] = os.path.dirname(script)
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
