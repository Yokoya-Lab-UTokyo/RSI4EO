"""Single-GPU execution of a two-process data-parallel training loop.

Each update of this recipe averages the gradients of R data-parallel processes
(DistributedDataParallel without buffer broadcasting). On one GPU the R per-process
micro-batches of an update are computed one after another and their gradients are
accumulated, so each optimizer step uses the same averaged gradient. Each emulated
process keeps its own state:

* its data stream (dataset seed = training seed + 10000 * rank),
* its Python, NumPy, CPU and CUDA random-number streams,
* its own BatchNorm running statistics, for the trained model and for the EMA copy.

Process 0's state lives in the real model and global generators; the others are kept
as shadows and swapped in around their micro-batches. Checkpoints hold process 0's state.
"""
import contextlib
import copy
import random

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader

SEED_STRIDE = 10000


def configure_determinism(enabled=True):
    torch.backends.cudnn.benchmark = not enabled
    torch.backends.cudnn.deterministic = enabled


def _worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def _batchnorm_buffers(module):
    buffers, statistics = [], []
    for child in module.modules():
        if isinstance(child, _BatchNorm):
            for name in ('running_mean', 'running_var', 'num_batches_tracked'):
                buffer = getattr(child, name, None)
                if buffer is not None:
                    buffers.append(buffer)
                    statistics.append(name != 'num_batches_tracked')
    return buffers, statistics


class RankEmulator:
    def __init__(self, ranks, dataset, loader_kwargs, seed, model, ema):
        assert ranks >= 1
        self.ranks = ranks
        self.loaders = []
        for rank in range(ranks):
            shard = dataset if rank == 0 else copy.copy(dataset)
            shard.seed = dataset.seed + rank * SEED_STRIDE
            generator = torch.Generator()
            generator.manual_seed(seed + rank)
            self.loaders.append(DataLoader(shard, generator=generator, worker_init_fn=_worker_init, **loader_kwargs))
        self.iterators = [iter(loader) for loader in self.loaders]
        # All processes seeded torch identically and Python/NumPy with seed + rank.
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        self.python = [random.Random(seed + rank).getstate() for rank in range(ranks)]
        self.numpy = [np.random.RandomState(seed + rank).get_state() for rank in range(ranks)]
        self.cpu = [cpu.clone() for _ in range(ranks)]
        self.cuda = [cuda.clone() for _ in range(ranks)]
        self.model_buffers, self.statistics = _batchnorm_buffers(model)
        self.ema_buffers, _ = _batchnorm_buffers(ema)
        self.model_shadow = [[b.detach().clone() for b in self.model_buffers] for _ in range(ranks)]
        self.ema_shadow = [[b.detach().clone() for b in self.ema_buffers] for _ in range(ranks)]

    def next_batch(self, rank):
        return next(self.iterators[rank])

    @contextlib.contextmanager
    def rank(self, rank):
        if rank == 0:
            yield
            return
        saved = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(),
                 [b.detach().clone() for b in self.model_buffers])
        random.setstate(self.python[rank])
        np.random.set_state(self.numpy[rank])
        torch.set_rng_state(self.cpu[rank])
        torch.cuda.set_rng_state(self.cuda[rank])
        with torch.no_grad():
            for buffer, shadow in zip(self.model_buffers, self.model_shadow[rank]):
                buffer.copy_(shadow)
        try:
            yield
        finally:
            self.python[rank], self.numpy[rank] = random.getstate(), np.random.get_state()
            self.cpu[rank], self.cuda[rank] = torch.get_rng_state(), torch.cuda.get_rng_state()
            with torch.no_grad():
                for buffer, shadow, original in zip(self.model_buffers, self.model_shadow[rank], saved[4]):
                    shadow.copy_(buffer)
                    buffer.copy_(original)
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            torch.set_rng_state(saved[2])
            torch.cuda.set_rng_state(saved[3])

    @torch.no_grad()
    def update_ema(self, decay):
        """EMA of the BatchNorm buffers of processes 1..R-1 (process 0 is updated by the recipe)."""
        for rank in range(1, self.ranks):
            for ema_buffer, model_buffer in zip(self.ema_shadow[rank], self.model_shadow[rank]):
                if ema_buffer.is_floating_point():
                    ema_buffer.lerp_(model_buffer, 1-decay)
                else:
                    ema_buffer.copy_(model_buffer)

    @torch.no_grad()
    def synchronize_batchnorm(self):
        """Average BatchNorm running statistics over the processes, as at each evaluation."""
        if self.ranks < 2:
            return
        for live, shadows in ((self.ema_buffers, self.ema_shadow), (self.model_buffers, self.model_shadow)):
            for index, (buffer, is_statistic) in enumerate(zip(live, self.statistics)):
                if not is_statistic:
                    continue
                mean = (buffer + sum(shadows[rank][index] for rank in range(1, self.ranks))) / self.ranks
                buffer.copy_(mean)
                for rank in range(1, self.ranks):
                    shadows[rank][index].copy_(mean)
