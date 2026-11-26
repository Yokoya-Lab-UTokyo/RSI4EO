"""Run one stage script with fixed seeds and deterministic GPU settings.

usage: python3 run_seeded.py SCRIPT [ARGS...]

The directory of SCRIPT is put first on sys.path, so the script imports the module
revisions stored next to it (see train.sh, codedir). The training scripts seed
Python, NumPy and PyTorch themselves (their recorded seeds); this wrapper seeds the
same generators beforehand with TRAIN_SEED (default 20261124) so that scripts
without their own seed are fixed as well. DataLoader worker seeds derive from the
PyTorch generator. The scripts switch cudnn.benchmark on; with
CUDNN_DETERMINISTIC=1 (default) that assignment is ignored and cuDNN runs in
deterministic mode. DETERMINISTIC_ALGOS=1 (default 0) additionally asks PyTorch for
deterministic kernels, with a warning (not an error) for ops that have none.
"""
import os
import random
import runpy
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

seed = int(os.environ.get('TRAIN_SEED', '20261124'))
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

if os.environ.get('CUDNN_DETERMINISTIC', '1') == '1':
    cudnn = torch.backends.cudnn
    cudnn.deterministic = True
    cudnn.benchmark = False
    type(cudnn).benchmark = property(lambda self: False, lambda self, value: None)
if os.environ.get('DETERMINISTIC_ALGOS', '0') == '1':
    torch.use_deterministic_algorithms(True, warn_only=True)

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
