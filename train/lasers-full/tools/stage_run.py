"""Run one training script with fixed seeds and, optionally, a fixed stopping point.

usage:
  stage_run.py [--seed N] [--exit-after-save REGEX COUNT] [--exit-after-print REGEX]
               [--exit-at-epoch N] [--copy-after-step STEP SRC DST] -- SCRIPT [SCRIPT ARGS ...]

* Seeds Python, NumPy and torch (CPU and CUDA) with --seed (default $TRAIN_SEED or 20261124)
  and sets cudnn.deterministic=True, cudnn.benchmark=False (TRAIN_CUDNN_DETERMINISTIC=0 turns
  the cudnn flags off). The training scripts then seed themselves with their own fixed seeds,
  as written in each script; DataLoader workers are seeded by torch from that state.
* --exit-after-save REGEX COUNT: stop the process right after the COUNT-th os.replace() whose
  destination file name matches REGEX (the scripts write checkpoints as <file>.tmp and then
  os.replace them, once per epoch). Used where a stage keeps the checkpoint
  of a given epoch.
* --exit-after-print REGEX: stop right after a printed line matching REGEX (the Qwen trainer
  prints "SAVED <dir>" once a per-epoch adapter directory is complete).
* --exit-at-epoch N: stop at the first JSON progress line of epoch N+1, i.e. after epoch N and
  everything the script writes at the end of epoch N (its last and best checkpoints). Used where a
  stage ends after epoch N.
* --copy-after-step STEP SRC DST: copy the directory SRC to DST once the first JSON progress
  line with "step" > STEP is printed, i.e. right after the periodic save of step STEP.
  The learning-rate schedules of the scripts depend only on the configured epochs and the
  data length, so stopping early never changes the schedule of the steps that were run.
* SMOKE_TEST=1: every DataLoader yields at most $SMOKE_TEST_BATCHES batches per pass
  (default 6) and reports that length, so each stage runs end to end in minutes. A stopping
  rule that a shortened run never reaches is not an error in this mode.
"""
import builtins
import json
import os
import random
import re
import runpy
import shutil
import sys


def parse(argv):
    if '--' not in argv:
        sys.exit('stage_run.py: missing "--" before the script')
    cut = argv.index('--')
    opts, rest = argv[:cut], argv[cut + 1:]
    if not rest:
        sys.exit('stage_run.py: no script given')
    o = {'seed': int(os.environ.get('TRAIN_SEED', '20261124')), 'save': None, 'print': None, 'epoch': None, 'copy': None}
    i = 0
    while i < len(opts):
        if opts[i] == '--seed':
            o['seed'] = int(opts[i + 1]); i += 2
        elif opts[i] == '--exit-after-save':
            o['save'] = (re.compile(opts[i + 1]), int(opts[i + 2])); i += 3
        elif opts[i] == '--exit-after-print':
            o['print'] = re.compile(opts[i + 1]); i += 2
        elif opts[i] == '--exit-at-epoch':
            o['epoch'] = int(opts[i + 1]); i += 2
        elif opts[i] == '--copy-after-step':
            o['copy'] = (int(opts[i + 1]), opts[i + 2], opts[i + 3]); i += 4
        else:
            sys.exit(f'stage_run.py: unknown option {opts[i]}')
    return o, rest[0], rest[1:]


def stop(reason):
    sys.stdout.write(f'[stage_run] {reason}; stopping here\n')
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


def copy_dir(src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    sys.stdout.write(f'[stage_run] copied {src} -> {dst}\n'); sys.stdout.flush()


def main():
    o, script, args = parse(sys.argv[1:])
    smoke = os.environ.get('SMOKE_TEST', '0') == '1'

    import numpy as np
    import torch
    random.seed(o['seed']); np.random.seed(o['seed'])
    torch.manual_seed(o['seed']); torch.cuda.manual_seed_all(o['seed'])
    deterministic = os.environ.get('TRAIN_CUDNN_DETERMINISTIC', '1') == '1'
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    print(f'[stage_run] seed {o["seed"]}, cudnn.deterministic={deterministic}, smoke={smoke}', flush=True)

    if smoke:
        cap = int(os.environ.get('SMOKE_TEST_BATCHES', '6'))
        from torch.utils.data import DataLoader
        real_len, real_iter = DataLoader.__len__, DataLoader.__iter__

        def short_len(self):
            return min(real_len(self), cap)

        def short_iter(self):
            for n, batch in enumerate(real_iter(self)):
                if n >= cap:
                    break
                yield batch
        DataLoader.__len__, DataLoader.__iter__ = short_len, short_iter

    state = {'saves': 0, 'copied': False}
    if o['save']:
        pattern, count = o['save']
        real_replace = os.replace

        def replace(src, dst, *a, **k):
            result = real_replace(src, dst, *a, **k)
            if pattern.search(os.path.basename(os.fspath(dst))):
                state['saves'] += 1
                if state['saves'] >= count:
                    stop(f'save {state["saves"]} of {os.fspath(dst)} written')
            return result
        os.replace = replace

    if o['print'] or o['copy'] or o['epoch']:
        real_print = builtins.print

        def watched_print(*a, **k):
            real_print(*a, **k)
            text = ' '.join(str(x) for x in a)
            progress = {}
            if text.startswith('{'):
                try:
                    progress = json.loads(text)
                except ValueError:
                    progress = {}
                if not isinstance(progress, dict):
                    progress = {}
            if o['epoch'] and isinstance(progress.get('epoch'), int) and progress['epoch'] > o['epoch']:
                stop(f'epoch {o["epoch"]} finished')
            if o['copy'] and not state['copied']:
                step = progress.get('step')
                if isinstance(step, int) and step > o['copy'][0]:
                    copy_dir(o['copy'][1], o['copy'][2]); state['copied'] = True
            if o['print'] and o['print'].search(text):
                stop(f'matched "{text.strip()}"')
        builtins.print = watched_print

    script = os.path.abspath(script)
    sys.argv = [script] + args
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name='__main__')

    # The script ended on its own.
    if o['copy'] and not state['copied']:
        if smoke:
            copy_dir(o['copy'][1], o['copy'][2])
        else:
            sys.exit(f'stage_run.py: step {o["copy"][0]} was never passed')
    if (o['save'] or o['print'] or o['epoch']) and not smoke:
        sys.exit('stage_run.py: the stopping point was never reached')


if __name__ == '__main__':
    main()
