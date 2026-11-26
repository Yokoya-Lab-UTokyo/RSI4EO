"""Run a 4-process data-parallel training recipe on a single GPU.

The recipes are defined for ``torchrun --nproc_per_node=4`` with
plain DistributedDataParallel (no SyncBatchNorm).  This module runs that
setting on one device:

* every optimizer step consumes the same four per-rank batches, in the same
  order, that DistributedSampler(shuffle=False) gave each rank;
* the gradient is the mean of the four per-rank losses (what DDP averages);
* each virtual rank keeps its own batch-norm running statistics and its own
  CUDA random stream, exactly as separate processes would;
* losses that were summed across ranks (the global Dice statistics) are
  computed exactly: a first no-grad pass collects the per-rank sums, the
  second pass back-propagates through the local share of the global sums.

Settings come from the environment so that the command lines (and the
argument dictionaries stored in checkpoints) stay unchanged:

  TRAIN_WORLD       number of virtual ranks (default 4)
  TRAIN_STOP_STEP   stop after this optimizer step (0 = run to --steps)
  TRAIN_KEEP_STEPS  comma-separated steps whose saved checkpoint is copied to
                    weights/archive/<out>_<step>.pt
  TRAIN_WORKERS     data-loader workers for the single process (default 16)
"""
import os
import shutil
from pathlib import Path

import torch

WORLD = int(os.environ.get('TRAIN_WORLD', '4'))
STOP_STEP = int(os.environ.get('TRAIN_STOP_STEP', '0') or 0)
KEEP_STEPS = {int(s) for s in os.environ.get('TRAIN_KEEP_STEPS', '').split(',') if s.strip()}
WORKERS = int(os.environ.get('TRAIN_WORKERS', '16'))
_STAT_SUFFIXES = ('running_mean', 'running_var', 'num_batches_tracked')


def configure_determinism():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)


class RankBatchSampler:
    """Yields, for each step, the batch of rank 0, then rank 1, ... rank W-1.

    DistributedSampler(shuffle=False) gives rank r the indices r, r+W, r+2W, ...
    and the per-rank DataLoader cuts them into consecutive batches.
    """

    def __init__(self, length, batch, world):
        self.length, self.batch, self.world = length, batch, world
        self.steps = length // (batch * world)

    def __len__(self):
        return self.steps * self.world

    def __iter__(self):
        b, w = self.batch, self.world
        for s in range(self.steps):
            for r in range(w):
                yield [r + w * (s * b + j) for j in range(b)]


def loader_kwargs(prefetch=3):
    k = dict(num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    if WORKERS:
        k['prefetch_factor'] = prefetch
    return k


def grouped(loader, world=WORLD):
    group = []
    for item in loader:
        group.append(item)
        if len(group) == world:
            yield group
            group = []


class _GlobalSums:
    """Cross-rank sums used by losses that were all-reduced across processes."""

    def __init__(self):
        self.mode = None      # None, 'collect' or 'apply'
        self.rank = 0
        self.calls = 0
        self.store = {}       # (rank, call index) -> tuple of tensors

    def __call__(self, *tensors):
        if self.mode is None:
            return tensors
        key = (self.rank, self.calls)
        self.calls += 1
        if self.mode == 'collect':
            self.store[key] = tuple(t.detach() for t in tensors)
            return tensors
        out = []
        w = WORLD
        for i, t in enumerate(tensors):
            others = sum(self.store[(q, key[1])][i] for q in range(w) if q != self.rank)
            # Value: the global sum. Gradient: W times the local share, because
            # the caller back-propagates loss / W (the DDP mean) while the
            # multi-process all-reduce back-propagated the full global term.
            out.append(t * w - t.detach() * (w - 1) + others)
        return tuple(out)


global_sums = _GlobalSums()


class Ranks:
    """Per-virtual-rank batch-norm statistics and CUDA random streams."""

    def __init__(self, model, seed, device, world=WORLD):
        self.world = world
        self.device = device
        self.buffers = [b for n, b in model.named_buffers() if n.endswith(_STAT_SUFFIXES)]
        self.bank = [[b.detach().clone() for b in self.buffers] for _ in range(world)]
        cur = torch.cuda.get_rng_state(device)
        self.rng = []
        for r in range(world):
            torch.cuda.manual_seed(seed + r)
            self.rng.append(torch.cuda.get_rng_state(device))
        torch.cuda.set_rng_state(cur, device)
        self.current = None

    @torch.no_grad()
    def _load(self, r):
        for b, s in zip(self.buffers, self.bank[r]):
            b.copy_(s)
        torch.cuda.set_rng_state(self.rng[r], self.device)

    @torch.no_grad()
    def _store(self, r):
        for b, s in zip(self.buffers, self.bank[r]):
            s.copy_(b)
        self.rng[r] = torch.cuda.get_rng_state(self.device)

    def step(self, batches, compute, two_pass=False):
        """Accumulate the mean-of-ranks gradient; return rank 0's loss."""
        w = len(batches)
        assert w == self.world
        if two_pass:
            global_sums.mode, global_sums.store = 'collect', {}
            with torch.no_grad():
                for r, batch in enumerate(batches):
                    self._load(r)
                    global_sums.rank, global_sums.calls = r, 0
                    compute(*batch)
            global_sums.mode = 'apply'
        first = None
        for r, batch in enumerate(batches):
            self._load(r)
            global_sums.rank, global_sums.calls = r, 0
            loss = compute(*batch)
            (loss / w).backward()
            self._store(r)
            if r == 0:
                first = loss.detach()
        global_sums.mode = None
        self._load(0)
        return first

    @torch.no_grad()
    def average_into(self, ema):
        """Mean of the per-rank running statistics (what an all-reduce mean gives)."""
        named = [(n, b) for n, b in ema.named_buffers() if n.endswith(_STAT_SUFFIXES)]
        assert len(named) == len(self.buffers)
        for i, (n, b) in enumerate(named):
            if n.endswith(('running_mean', 'running_var')):
                b.copy_(torch.stack([self.bank[r][i].float() for r in range(self.world)]).mean(0).to(b.dtype))


def after_step(step, weights_dir, out):
    """Archive kept checkpoints; return True when training should stop."""
    if step in KEEP_STEPS:
        src = Path(weights_dir) / (out + '_last.pt')
        dst = Path(weights_dir) / 'archive' / ('%s_%d.pt' % (out, step))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, str(dst) + '.tmp')
        os.replace(str(dst) + '.tmp', dst)
    return bool(STOP_STEP) and step >= STOP_STEP


def time_up(started, limit):
    """The wall-clock guard is disabled: one GPU is slower than four,
    and none of the checkpoints used was cut by that guard."""
    return False
