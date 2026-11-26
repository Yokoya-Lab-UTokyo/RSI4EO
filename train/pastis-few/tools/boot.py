"""Run one training command in this process with fixed seeds and deterministic GPU kernels.

    python3 boot.py <script.py> [args...]      (cwd = the stage's code tree)

What it adds around the unchanged script:
  * seeds Python, NumPy and torch (CPU and CUDA) with TRAIN_SEED before the script starts; scripts
    that seed themselves from --seed override this;
  * numpy.random.default_rng() called without a seed (the data loaders do this inside
    DataLoader workers) gets a seed derived from TRAIN_SEED, the torch seed of the process (fixed by
    the script's --seed and the DataLoader worker id) and a per-process call counter;
  * cudnn.deterministic=True and cudnn.benchmark=False, kept even when the script sets
    benchmark=True (CUDNN_DETERMINISTIC=0 keeps the script's own setting);
  * STRICT_DETERMINISTIC=1 (default): torch.use_deterministic_algorithms(True), and F.cross_entropy with
    class-index targets is computed by tools/det_ce.py (same loss, written with element-wise ops and
    plain sums, because the CUDA nll_loss2d forward has no deterministic implementation); together
    with CUBLAS_WORKSPACE_CONFIG (set by stage.py) a stage gives the same bytes on every run.
    STRICT_DETERMINISTIC=warn: the same, but ops without a deterministic implementation only warn.
    STRICT_DETERMINISTIC=0: neither (the earlier behaviour);
  * KEEP_STEPS=s1,s2: when the script writes a checkpoint dict with one of these 'step' values, a
    copy is stored next to it as <stem>_s<step>.pt; STOP_AFTER_STEP=s ends the process after it;
  * SMOKE_TEST=1 with SMOKE_IDS=<file>: Path.glob over the training inputs and the raw
    series cache only returns the listed series (the smoke test builds its caches from them).
"""
import os
import pathlib
import random
import runpy
import shutil
import sys

SEED = int(os.environ.get('TRAIN_SEED', '20261125'))
random.seed(SEED)
import numpy as np  # noqa: E402
np.random.seed(SEED % 2**32)
import torch  # noqa: E402
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

_default_rng = np.random.default_rng
_calls = [0]


def default_rng(seed=None, *args, **kwargs):
    if seed is None:
        _calls[0] += 1
        seed = np.random.SeedSequence([SEED, torch.initial_seed() % 2**63, _calls[0]])
    return _default_rng(seed, *args, **kwargs)


np.random.default_rng = default_rng

if os.environ.get('CUDNN_DETERMINISTIC', '1') == '1':
    import torch.backends.cudnn as cudnn
    cls = type(cudnn)
    if cls.__name__ == 'CudnnModule':
        cls.benchmark = property(lambda self: torch._C._get_cudnn_benchmark(),
                                 lambda self, value: torch._C._set_cudnn_benchmark(False))
        cls.deterministic = property(lambda self: torch._C._get_cudnn_deterministic(),
                                     lambda self, value: torch._C._set_cudnn_deterministic(True))
    torch._C._set_cudnn_benchmark(False)
    torch._C._set_cudnn_deterministic(True)
    if cls.__name__ != 'CudnnModule':
        print('[repro] warning: cudnn flags cannot be pinned; the script may change them', flush=True)

STRICT = os.environ.get('STRICT_DETERMINISTIC', '1')
if STRICT in ('1', 'warn'):
    import importlib.util
    import torch.nn.functional as F
    _spec = importlib.util.spec_from_file_location('det_ce', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'det_ce.py'))
    _det = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_det)
    F.cross_entropy = _det.det_cross_entropy
    torch.use_deterministic_algorithms(True, warn_only=(STRICT == 'warn'))
    print(f'[repro] deterministic algorithms on ({"warn only" if STRICT == "warn" else "strict"}); '
          'cross_entropy computed by det_ce', flush=True)

KEEP = {int(x) for x in os.environ.get('KEEP_STEPS', '').split(',') if x.strip()}
STOP = int(os.environ.get('STOP_AFTER_STEP', '0') or 0)
_save, _replace, _pending = torch.save, os.replace, {}


def _written(path, step):
    if step in KEEP:
        stem, ext = os.path.splitext(path)
        shutil.copyfile(path, f'{stem}_s{step}{ext}')
        print(f'[repro] kept {stem}_s{step}{ext}', flush=True)
    if STOP and step >= STOP:
        print(f'[repro] step {step} reached; stopping as configured', flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def save(obj, f, *args, **kwargs):
    result = _save(obj, f, *args, **kwargs)
    if (KEEP or STOP) and isinstance(f, (str, os.PathLike)) and isinstance(obj, dict) \
            and isinstance(obj.get('step'), int):
        path = os.fspath(f)
        if path.endswith('.tmp'):
            _pending[path] = obj['step']
        else:
            _written(path, obj['step'])
    return result


def replace(src, dst, *args, **kwargs):
    result = _replace(src, dst, *args, **kwargs)
    step = _pending.pop(os.fspath(src), None)
    if step is not None:
        _written(os.fspath(dst), step)
    return result


torch.save, os.replace = save, replace

if os.environ.get('SMOKE_TEST') == '1' and os.environ.get('SMOKE_IDS'):
    IDS = set(pathlib.Path(os.environ['SMOKE_IDS']).read_text().split())
    ROOTS = {'/app/data/train/inputs', '/app/cache/raw'}
    _glob = pathlib.Path.glob

    def glob(self, pattern, *args, **kwargs):
        found = _glob(self, pattern, *args, **kwargs)
        if str(self).rstrip('/') in ROOTS:
            return (p for p in found if p.stem.removeprefix('S2_') in IDS)
        return found

    pathlib.Path.glob = glob

script, sys.argv = sys.argv[1], sys.argv[1:]
sys.path[0:1] = [os.path.dirname(os.path.abspath(script)), os.getcwd()]   # not tools/ itself
runpy.run_path(script, run_name='__main__')
