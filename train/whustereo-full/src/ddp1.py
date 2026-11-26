"""Run a script written for `torchrun --nproc_per_node=4` on a single GPU.

usage: python3 ddp1.py SCRIPT [script args...]

How the 4-GPU data-parallel run is executed on one GPU (world size DDP_WORLD_SIZE, default 4):
  * torch.distributed calls become single-process no-ops (rank 0 of WORLD).
  * DistributedSampler + DataLoader: every step loads the samples that ranks 0..WORLD-1 load
    (same permutation as torch's DistributedSampler) as one batch of WORLD*B.
  * DistributedDataParallel: the wrapped model runs the batch as WORLD micro-batches of the
    per-GPU size B. Each micro-batch is activation-checkpointed (DDP_CHECKPOINTING=1), so peak
    memory stays close to that of one GPU of the 4-GPU run. BatchNorm running statistics are
    updated only by micro-batch 0, as with DDP's rank-0 buffer broadcast. The loss is then
    computed by the script on the concatenated outputs (normalised over the whole step).
  * Clock: inside SCRIPT only, `time.time()` is replaced by a clock driven by the number of
    optimizer steps taken, from a table of elapsed seconds per step (STEP_CLOCK, json
    [[step, seconds], ...]), so the time-based learning-rate schedules and time limits of the
    training scripts give the same schedule and end step on any hardware. STOP_STEP/STOP_SECONDS
    make the time limit trigger exactly at the given step.
  * Checkpoints: when the script saves its regular checkpoint (dict with 'step') at a step listed
    in KEEP_STEPS, a copy `<out stem>.s<step>.pt` is kept. STOP_AFTER ends the run after the
    checkpoint of that step has been written.
"""
import os, sys, json, math, shutil, bisect, time

WORLD = int(os.environ.get('DDP_WORLD_SIZE', '4'))
os.environ.update(RANK='0', LOCAL_RANK='0', WORLD_SIZE=str(WORLD), LOCAL_WORLD_SIZE=str(WORLD),
                  MASTER_ADDR='127.0.0.1', MASTER_PORT='29500')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
import torch.distributed as dist
import torch.utils.data as tud
import torch.utils.data.distributed as tudd
import torch.utils.data.dataloader as tudl
import torch.nn.parallel as tnp
import torch.nn.parallel.distributed as tnpd
import torch.utils.checkpoint as tuc

if os.environ.get('DETERMINISTIC', '1') == '1':
    torch.use_deterministic_algorithms(True, warn_only=True)
CKPT = os.environ.get('DDP_CHECKPOINTING', '1') == '1'

# ---------------------------------------------------------------- torch.distributed
_state = {'init': False}
def _noop(*a, **k): return None
def _init(*a, **k): _state['init'] = True
def _destroy(*a, **k): _state['init'] = False
def _all_gather(tensor_list, tensor, *a, **k):
    for t in tensor_list: t.copy_(tensor)
def _all_gather_object(object_list, obj, *a, **k):
    for i in range(len(object_list)): object_list[i] = obj
dist.init_process_group = _init
dist.destroy_process_group = _destroy
dist.is_initialized = lambda: _state['init']
dist.get_rank = lambda *a, **k: 0
dist.get_world_size = lambda *a, **k: WORLD
for _n in ('barrier', 'all_reduce', 'broadcast', 'reduce', 'broadcast_object_list'):
    setattr(dist, _n, _noop)
dist.all_gather = _all_gather
dist.all_gather_object = _all_gather_object

# ---------------------------------------------------------------- sampler / loader
class EmuSampler(tud.Sampler):
    """Same index assignment as torch.utils.data.DistributedSampler, for all ranks at once."""
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0, drop_last=False):
        self.dataset, self.shuffle, self.seed, self.drop_last, self.epoch = dataset, shuffle, seed, drop_last, 0
        n = len(dataset)
        self.num_samples = math.ceil((n - WORLD) / WORLD) if drop_last and n % WORLD else math.ceil(n / WORLD)
        self.total_size = self.num_samples * WORLD
    def set_epoch(self, epoch): self.epoch = epoch
    def per_rank(self):
        n = len(self.dataset)
        if self.shuffle:
            g = torch.Generator(); g.manual_seed(self.seed + self.epoch)
            idx = torch.randperm(n, generator=g).tolist()
        else:
            idx = list(range(n))
        if not self.drop_last:
            pad = self.total_size - len(idx)
            idx += idx[:pad] if pad <= len(idx) else (idx * math.ceil(pad / len(idx)))[:pad]
        else:
            idx = idx[:self.total_size]
        return [idx[r:self.total_size:WORLD] for r in range(WORLD)]
    def __iter__(self): return iter(self.per_rank()[0])
    def __len__(self): return self.num_samples

class EmuBatchSampler:
    def __init__(self, sampler, batch_size, drop_last):
        self.sampler, self.b, self.drop_last = sampler, batch_size, drop_last
    def __len__(self):
        n = self.sampler.num_samples
        return n // self.b if self.drop_last else math.ceil(n / self.b)
    def __iter__(self):
        ranks = self.sampler.per_rank()
        for k in range(len(self)):
            batch = []
            for r in range(WORLD): batch += ranks[r][k * self.b:(k + 1) * self.b]
            yield batch

_DataLoader = tud.DataLoader
class EmuDataLoader(_DataLoader):
    def __init__(self, dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None, num_workers=0,
                 collate_fn=None, pin_memory=False, drop_last=False, **kw):
        if isinstance(sampler, EmuSampler):
            # one loader feeds all WORLD ranks: LOADER_WORKER_MULT x the workers of one rank (default WORLD),
            # i.e. the total number of loader workers of the 4-GPU run
            if num_workers: num_workers = min(num_workers * int(os.environ.get('LOADER_WORKER_MULT', WORLD)),
                                              max(1, (os.cpu_count() or 8) - 2), 32)
            super().__init__(dataset, batch_sampler=EmuBatchSampler(sampler, batch_size, drop_last),
                             num_workers=num_workers, collate_fn=collate_fn, pin_memory=pin_memory, **kw)
        else:
            super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                             batch_sampler=batch_sampler, num_workers=num_workers, collate_fn=collate_fn,
                             pin_memory=pin_memory, drop_last=drop_last, **kw)
tud.DataLoader = tudl.DataLoader = EmuDataLoader
tud.DistributedSampler = tudd.DistributedSampler = EmuSampler

# ---------------------------------------------------------------- model wrapper
_bn_flag = {'allow': True}
def _in_backward():
    return torch._C._current_graph_task_id() != -1
def _bn_pre(module, inputs):
    if module.training and module.track_running_stats and (not _bn_flag['allow'] or _in_backward()):
        module._bn_saved = [b.detach().clone() if b is not None else None
                               for b in (module.running_mean, module.running_var, module.num_batches_tracked)]
def _bn_post(module, inputs, output):
    saved = getattr(module, '_bn_saved', None)
    if saved is not None:
        for b, s in zip((module.running_mean, module.running_var, module.num_batches_tracked), saved):
            if b is not None: b.data.copy_(s)
        module._bn_saved = None

def _first_batch(obj):
    if torch.is_tensor(obj): return obj.shape[0] if obj.ndim else None
    if isinstance(obj, (list, tuple)):
        for o in obj:
            n = _first_batch(o)
            if n is not None: return n
    if isinstance(obj, dict):
        for o in obj.values():
            n = _first_batch(o)
            if n is not None: return n
    return None
def _slice(obj, c, n):
    m = n // WORLD
    if torch.is_tensor(obj): return obj[c * m:(c + 1) * m] if obj.ndim and obj.shape[0] == n else obj
    if isinstance(obj, tuple): return tuple(_slice(o, c, n) for o in obj)
    if isinstance(obj, list): return [_slice(o, c, n) for o in obj]
    if isinstance(obj, dict): return {k: _slice(v, c, n) for k, v in obj.items()}
    return obj
def _cat(outs, m):
    o0 = outs[0]
    if torch.is_tensor(o0):
        if o0.ndim == 0: return torch.stack(outs).mean()
        return torch.cat(outs, 0) if o0.shape[0] == m else o0
    if isinstance(o0, tuple): return tuple(_cat([o[i] for o in outs], m) for i in range(len(o0)))
    if isinstance(o0, list): return [_cat([o[i] for o in outs], m) for i in range(len(o0))]
    if isinstance(o0, dict): return {k: _cat([o[k] for o in outs], m) for k in o0}
    return o0

class ChunkDDP(torch.nn.Module):
    def __init__(self, module, device_ids=None, *a, **k):
        super().__init__()
        self.module = module
        for mod in module.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.register_forward_pre_hook(_bn_pre); mod.register_forward_hook(_bn_post)
    def _call(self, args, kwargs): return self.module(*args, **kwargs)
    def forward(self, *args, **kwargs):
        n = _first_batch((args, kwargs))
        if not (self.training and torch.is_grad_enabled()) or n is None or n % WORLD or n < WORLD:
            return self.module(*args, **kwargs)
        outs = []
        try:
            for c in range(WORLD):
                _bn_flag['allow'] = c == 0
                a, k = _slice(args, c, n), _slice(kwargs, c, n)
                outs.append(tuc.checkpoint(self._call, a, k, use_reentrant=False) if CKPT else self.module(*a, **k))
        finally:
            _bn_flag['allow'] = True
        return _cat(outs, n // WORLD)
    def no_sync(self):
        import contextlib
        return contextlib.nullcontext()
tnp.DistributedDataParallel = tnpd.DistributedDataParallel = ChunkDDP

# ---------------------------------------------------------------- clock
_steps = [0]
import torch.optim.optimizer as _too  # noqa: E402
_too.register_optimizer_step_post_hook(lambda opt, a, k: _steps.__setitem__(0, _steps[0] + 1))
_table = None
if os.environ.get('STEP_CLOCK'):
    _rows = [(0, 0.0)] + [(int(r[0]), float(r[1])) for r in json.load(open(os.environ['STEP_CLOCK']))]
    _xs = [r[0] for r in _rows]; _ys = [r[1] for r in _rows]; _table = (_xs, _ys)
STOP_STEP = int(os.environ['STOP_STEP']) if os.environ.get('STOP_STEP') else None
STOP_SECONDS = float(os.environ.get('STOP_SECONDS', 'inf'))
_t0 = time.time()
def _elapsed(s):
    xs, ys = _table
    if s >= xs[-1]:
        rate = (ys[-1] - ys[-2]) / max(1, xs[-1] - xs[-2]) if len(xs) > 1 else 0.
        return ys[-1] + rate * (s - xs[-1])
    i = bisect.bisect_right(xs, s)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (s - x0) / max(1, x1 - x0)
def step_clock():
    if _table is None: return time.time()
    s = _steps[0]; v = _elapsed(s)
    if STOP_STEP is not None:
        v = max(v, STOP_SECONDS + 1.) if s >= STOP_STEP else min(v, STOP_SECONDS - 1e-3)
    return _t0 + v

# ---------------------------------------------------------------- checkpoint copies
KEEP = {int(x) for x in os.environ.get('KEEP_STEPS', '').split(',') if x}
STOP_AFTER = int(os.environ['STOP_AFTER']) if os.environ.get('STOP_AFTER') else None
_pending = {}
def _after_write(path, step):
    if not path.endswith('.pt') or path.endswith('_best.pt'): return
    if step in KEEP:
        shutil.copyfile(path, path[:-3] + f'.s{step}.pt'); print(f'[ddp1] kept {path} step {step}', flush=True)
    if STOP_AFTER is not None and step >= STOP_AFTER:
        print(f'[ddp1] stopping after step {step}', flush=True); raise SystemExit(0)
_save = torch.save
def _save_hook(obj, f, *a, **k):
    _save(obj, f, *a, **k)
    if isinstance(f, (str, os.PathLike)) and isinstance(obj, dict) and isinstance(obj.get('step'), int):
        p = os.fspath(f)
        if p.endswith('.tmp'): _pending[p] = obj['step']
        else: _after_write(p, obj['step'])
torch.save = _save_hook
_replace = os.replace
def _replace_hook(src, dst, *a, **k):
    _replace(src, dst, *a, **k)
    s = _pending.pop(os.fspath(src), None)
    if s is not None: _after_write(os.fspath(dst), s)
os.replace = _replace_hook

# ---------------------------------------------------------------- run
script = os.path.abspath(sys.argv[1]); sys.argv = sys.argv[1:]
source = open(script, encoding='utf-8').read()
print(f'[ddp1] world={WORLD} ckpt={CKPT} clock={"table" if _table else "wall"} keep={sorted(KEEP)} '
      f'stop_step={STOP_STEP} stop_after={STOP_AFTER} time.time() sites={source.count("time.time()")}', flush=True)
source = source.replace('time.time()', '__step_clock__()')
sys.path.insert(0, os.path.dirname(script))
g = {'__name__': '__main__', '__file__': script, '__builtins__': __builtins__, '__step_clock__': step_clock}
exec(compile(source, script, 'exec'), g)
