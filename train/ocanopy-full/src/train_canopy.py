"""Masked height regression on one GPU, equivalent to 4-GPU data parallelism.

Every optimiser step consumes `world * batch` crops (the dataset is
index-deterministic), split into `world` micro-batches of `batch` crops, with
gradients accumulated and normalised by the valid-pixel count of the whole step,
as the all-reduced loss of a `world`-GPU data-parallel step.

Normalisation statistics are kept per replica, without buffer broadcasting: each
replica updates its own running statistics from its own micro-batch, and every
evaluation first averages them over the replicas (floating buffers) or takes
replica 0's (integer buffers). Replica r's statistics live in a separate copy
that is swapped in for micro-batch r.
"""
import argparse
import copy
import json
import math
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from canopy_model import build_model
from dataset import Crops, make_split


def write_json(path, data):
    path=Path(path)
    temp=path.with_name(path.name+f'.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(data,indent=2))
    os.replace(temp,path)


def atomic_save(model, path, step, args, metrics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    tmp = f'{path}.{uuid.uuid4().hex}.tmp'
    torch.save({'model': state, 'step': step, 'args': vars(args), 'metrics': metrics}, tmp)
    os.replace(tmp, path)


def seed_everything(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def share_statistics(replicas):
    """Average floating buffers over replicas and take replica 0's integer buffers, in place."""
    for group in zip(*replicas):
        if group[0].is_floating_point():
            shared = torch.stack(group).sum(0) / len(group)
        else:
            shared = group[0].clone()
        for t in group:
            t.copy_(shared)


@torch.inference_mode()
def evaluate_holdout(model, loader, device):
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for x, y, mask in loader:
        x, y, mask = (v.to(device, non_blocking=True) for v in (x, y, mask))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = model(x).float().clamp(0, 60)
        e = p - y
        totals += torch.stack(((e.abs()*mask).sum(), (e.square()*mask).sum(), (e*mask).sum(), mask.sum())).double()
    a, s, e, n = totals.tolist()
    model.train()
    return {'mae': a/max(n,1), 'rmse': math.sqrt(s/max(n,1)), 'bias': e/max(n,1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='dino_v1')
    p.add_argument('--arch', default='dino_r18')
    p.add_argument('--steps', type=int, default=24000)
    p.add_argument('--crop', type=int, default=448)
    p.add_argument('--batch', type=int, default=16, help='Crops per micro-batch (per-GPU batch of the data-parallel setting)')
    p.add_argument('--world', type=int, default=4, help='Micro-batches per optimiser step (GPU count of the data-parallel setting)')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--encoder-lr', type=float, default=3e-5)
    p.add_argument('--cnn-lr', type=float, default=1.5e-4)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--val-every', type=int, default=1000)
    p.add_argument('--val-crop', type=int, default=640)
    p.add_argument('--val-batch', type=int, default=8)
    p.add_argument('--nval', type=int, default=768)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--initialize-from')
    p.add_argument('--freeze', type=int, default=0)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--no-scale', action='store_true')
    p.add_argument('--all-data', action='store_true')
    p.add_argument('--clip-loss',action='store_true',help='Match scored height clipping with a straight-through derivative')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--holdout-limit', type=int, default=0, help='Evaluate only the first N holdout tiles (quick tests)')
    p.add_argument('--out-dir', default='.')
    args = p.parse_args()
    world = args.world
    out = Path(args.out_dir)
    (out/'weights').mkdir(parents=True, exist_ok=True)
    (out/'logs').mkdir(parents=True, exist_ok=True)
    (out/'configs').mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    seed_everything(args.seed, args.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda', 0)
    model = build_model(args.arch, pretrained=not bool(args.initialize_from)).to(device)
    if args.initialize_from:
        ckpt = torch.load(args.initialize_from, map_location='cpu', weights_only=False)
        source = ckpt.get('model', ckpt)
        own = model.state_dict()
        matching = {k:v for k,v in source.items() if k in own and v.shape==own[k].shape}
        expanded=[]
        for key,value in source.items():
            if key in own and value.ndim==4 and own[key].ndim==4 and value.shape[1]==3 and own[key].shape[1]==4:
                if value.shape[0]==own[key].shape[0] and value.shape[2:]==own[key].shape[2:]:
                    adapted=torch.zeros_like(own[key])
                    adapted[:,:3].copy_(value)
                    matching[key]=adapted
                    expanded.append(key)
        result = model.load_state_dict(matching, strict=False)
        print(json.dumps({'initialization':args.initialize_from,'missing':result.missing_keys,'unexpected':result.unexpected_keys,'expanded_rgb_weights':expanded}),flush=True)
    if hasattr(model, 'encoder'):
        model.encoder.freeze_first(args.freeze)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('encoder.'):
            layer = int(name.split('.')[2]) if name.startswith('encoder.blocks.') else (23 if '.norm.' in name else 0)
            lr = args.encoder_lr * (.8 ** ((23-layer)//6))
        elif name.startswith(('stem.', 'stages.')):
            lr = args.cnn_lr
        else:
            lr = args.lr
        decay = .02 if param.ndim >= 2 else 0.
        groups.setdefault((lr, decay), []).append(param)
    opt = torch.optim.AdamW([{'params': v, 'lr': k[0], 'initial_lr': k[0], 'weight_decay': k[1]} for k, v in groups.items()], fused=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema_params = list(ema.parameters())
    model_params = list(model.parameters())
    # Replica 0 uses the live buffers; replicas 1..world-1 keep their own copies.
    stats = [list(model.buffers())] + [[b.clone() for b in model.buffers()] for _ in range(world-1)]
    ema_stats = [list(ema.buffers())] + [[b.clone() for b in ema.buffers()] for _ in range(world-1)]
    scratch = [b.clone() for b in model.buffers()]
    runner = torch.compile(model) if args.compile else model
    train_ids, val_ids = make_split(nval=args.nval)
    if args.all_data:
        train_ids += val_ids
    if args.holdout_limit:
        val_ids = val_ids[:args.holdout_limit]
    write_json(out/'configs/train_ids.json',train_ids)
    write_json(out/'configs/holdout_ids.json',val_ids)
    write_json(out/f'configs/{args.name}.json',vars(args))
    # Crop i of step s is dataset index (s-1)*world*batch + i; in the data-parallel setting
    # GPU r takes indices [r*batch, (r+1)*batch) of every step.
    dataset = Crops(train_ids, crop=args.crop, length=args.steps*args.batch*world, seed=args.seed, scale=not args.no_scale)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=True, prefetch_factor=3,
                        worker_init_fn=seed_worker, generator=generator)
    vd = Crops(val_ids, crop=args.val_crop, length=len(val_ids), augment=False)
    vl = DataLoader(Subset(vd, list(range(len(vd)))), batch_size=args.val_batch,
                    num_workers=4, pin_memory=True, persistent_workers=True,
                    worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(args.seed))
    started, running_loss, running_n = time.monotonic(), 0., 0
    best, ema_updates = float('inf'), 0
    train_log = out/f'logs/{args.name}.jsonl'
    print(json.dumps({'event':'start', 'args':vars(args), 'train_tiles':len(train_ids), 'world':world}), flush=True)
    model.train()
    micro = iter(loader)
    for step in range(1, args.steps+1):
        batches = [next(micro) for _ in range(world)]
        batches = [tuple(v.to(device, non_blocking=True) for v in b) for b in batches]
        progress = max(0, step-args.warmup) / max(1, args.steps-args.warmup)
        lr_scale = min(1., step/max(1,args.warmup)) * (.08 + .92 * .5 * (1+math.cos(math.pi*progress)))
        for g in opt.param_groups:
            g['lr'] = g['initial_lr'] * lr_scale
        opt.zero_grad(set_to_none=True)
        denom = sum(b[2].sum() for b in batches).detach().clamp_min(1)
        step_loss = 0.
        for r, (x, y, mask) in enumerate(batches):
            if r:
                with torch.no_grad():
                    torch._foreach_copy_(scratch, stats[0])
                    torch._foreach_copy_(stats[0], stats[r])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = runner(x)
            pred=pred.float()
            if args.clip_loss:
                # Keep a corrective gradient for out-of-range predictions, while
                # correctly assigning zero error to negative ground estimates.
                pred=pred+(pred.clamp(0,60)-pred).detach()
            # Same gradient as the data-parallel mean of per-GPU losses sum*world/denom.
            loss = ((pred-y).abs()*mask).sum() / denom
            loss.backward()
            step_loss = step_loss + loss.detach()
            if r:
                with torch.no_grad():
                    torch._foreach_copy_(stats[r], stats[0])
                    torch._foreach_copy_(stats[0], scratch)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        if step % 5 == 0:
            ema_updates += 1
            decay = min(.995, (1+ema_updates)/(10+ema_updates))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1-decay)
                for es, ms in zip(ema_stats, stats):
                    for eb, mb in zip(es, ms):
                        if eb.is_floating_point():
                            eb.lerp_(mb, 1-decay)
                        else:
                            eb.copy_(mb)
        # The logged value is the masked L1 loss of the whole step.
        running_loss = running_loss + step_loss
        running_n += 1
        elapsed = time.monotonic()-started
        if step % 50 == 0:
            row = {'step':step, 'loss':running_loss.item()/running_n, 'lr':args.lr*lr_scale, 'elapsed_s':round(elapsed,1),
                   'samples_s':round(step*args.batch*world/elapsed,1)}
            print(json.dumps(row), flush=True)
            with train_log.open('a') as f:
                f.write(json.dumps(row)+'\n')
            running_loss, running_n = 0., 0
        if step == 50:
            atomic_save(model, out/f'weights/{args.name}_best.pt', step, args)
        if step % args.val_every == 0 or step == args.steps:
            share_statistics(stats)
            metrics = evaluate_holdout(model, vl, device)
            share_statistics(ema_stats)
            emetrics = evaluate_holdout(ema, vl, device)
            row = {'step':step, 'elapsed_s':round(time.monotonic()-started,1), 'holdout':metrics, 'ema_holdout':emetrics}
            print(json.dumps(row), flush=True)
            with train_log.open('a') as f:
                f.write(json.dumps(row)+'\n')
            atomic_save(model, out/f'weights/{args.name}_last.pt', step, args, metrics)
            atomic_save(ema, out/f'weights/{args.name}_ema.pt', step, args, emetrics)
            use_ema = emetrics['mae'] < metrics['mae']
            chosen = emetrics if use_ema else metrics
            if chosen['mae'] < best:
                best = chosen['mae']
                atomic_save(ema if use_ema else model, out/f'weights/{args.name}_best.pt', step, args, chosen)
    print(json.dumps({'event':'finished', 'step':step, 'best_holdout_mae':best, 'seconds':time.monotonic()-started,
                      'peak_gpu_memory_gb':round(torch.cuda.max_memory_allocated()/2**30,1)}), flush=True)


if __name__ == '__main__':
    main()
