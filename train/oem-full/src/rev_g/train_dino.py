"""Distributed fine-tuning, EMA checkpoints, and validation on supplied training tiles."""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from dino_model import create_model
from rank_emulation import RankEmulator, configure_determinism
from dino_data import CropDataset, ValidationCrops, ValidationTiles, get_split


def segmentation_loss(logits, target, dice_weight=.5, smoothing=0., focal_gamma=0., ohem=0., class_weights=None, boundary_weight=0.):
    valid = target != 255
    ce_map = F.cross_entropy(logits.float(), target, ignore_index=255, label_smoothing=smoothing,
                             reduction='none',weight=class_weights)
    if boundary_weight:
        edges = torch.zeros_like(valid)
        edges[:, 1:] |= (target[:, 1:] != target[:, :-1]) & valid[:, 1:] & valid[:, :-1]
        edges[:, :, 1:] |= (target[:, :, 1:] != target[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
        edges = F.max_pool2d(edges[:, None].float(), 5, 1, 2)[:, 0]
        ce_map = ce_map * (1 + boundary_weight * edges)
    if focal_gamma:
        with torch.no_grad():
            confidence=logits.float().softmax(1).gather(1,target.clamp(0,7)[:,None])[:,0]
        ce_map=ce_map*(1-confidence).pow(focal_gamma)
    if ohem:
        selected=ce_map[valid]
        if selected.numel():
            count=max(1,round(selected.numel()*ohem))
            ce=selected.topk(count,sorted=False).values.mean()
        else:
            ce=ce_map.sum()
    else:
        ce=ce_map.sum()/valid.sum().clamp_min(1)
    if dice_weight == 0:
        return ce
    onehot = F.one_hot(target.clamp(0, 7), 8).permute(0, 3, 1, 2).float() * valid[:, None]
    prob = logits.float().softmax(1) * valid[:, None]
    intersection = (prob * onehot).sum((0, 2, 3))
    cardinality = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    dice = 1 - (2 * intersection + 1) / (cardinality + 1)
    return ce + dice_weight * (dice * present).sum() / present.sum().clamp_min(1)


def lovasz_loss(logits, target):
    """Multiclass Lovasz extension, sampled every second pixel for efficient sorting."""
    prob = logits.float()[:, :, ::2, ::2].softmax(1).permute(0, 2, 3, 1).reshape(-1, 8)
    lab = target[:, ::2, ::2].reshape(-1)
    valid = lab != 255
    prob, lab = prob[valid], lab[valid]
    losses, present = [], []
    for cl in range(8):
        foreground = (lab == cl).float()
        errors, permutation = (foreground-prob[:, cl]).abs().sort(descending=True)
        foreground = foreground[permutation]
        count = foreground.sum()
        intersection = count-foreground.cumsum(0)
        union = count+(1-foreground).cumsum(0)
        jaccard = 1-intersection/union.clamp_min(1)
        gradient = torch.cat([jaccard[:1], jaccard[1:]-jaccard[:-1]])
        losses.append((errors*gradient).sum()*(count > 0))
        present.append((count > 0).float())
    return torch.stack(losses).sum()/torch.stack(present).sum().clamp_min(1)


@torch.inference_mode()
def evaluate(model, loader, device, distributed):
    model.eval()
    confusion = torch.zeros((8, 8), device=device, dtype=torch.float64)
    for batch in loader:
        x, y = batch[:2]
        regions = batch[2].to(device) if len(batch) == 3 else None
        x = x.to(device, non_blocking=True).float().div_(255)
        y = y.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = model(x, regions).argmax(1)
        valid = y != 255
        confusion += torch.bincount((y[valid]*8+p[valid]), minlength=64).reshape(8, 8)
    if distributed:
        dist.all_reduce(confusion)
    iou = confusion.diag() / (confusion.sum(0)+confusion.sum(1)-confusion.diag()).clamp_min(1)
    return iou.mean().item(), iou.tolist()


@torch.inference_mode()
def evaluate_full(model, loader, device, distributed, crop, whole=False, tta=1):
    from infer_dino import tiled_predict, whole_predict
    model.eval()
    confusion = torch.zeros((8, 8), device=device, dtype=torch.float64)
    for batch in loader:
        x, y, region = batch[:3]
        meta = None
        if len(batch) == 4:
            from geo_context import read_geo
            meta = read_geo(batch[3][0])
        x = x[0].to(device, non_blocking=True).float().div_(255)
        y = y[0].to(device, non_blocking=True)
        original_size=x.shape[-2:]
        scale=1.
        if getattr(model,'input_gsd',0):
            from geo_context import resolution_scale
            scale=resolution_scale(meta,region[0],model.input_gsd,model.gsd_regions)
            if scale!=1:
                x=F.interpolate(x[None],size=tuple(max(16,round(n*scale)) for n in original_size),mode='bilinear',align_corners=False)[0]
        if whole:
            prob = whole_predict(model, x, size=crop, tta=tta, region=region[0], geo_meta=meta)
        else:
            prob = tiled_predict(model, x, crop=crop, stride=crop*3//4, tta=tta, batch_size=12, region=region[0], geo_meta=meta, image_scale=scale)
        if prob.shape[-2:]!=original_size:
            prob=F.interpolate(prob[None],size=original_size,mode='bilinear',align_corners=False)[0]
        p = prob.argmax(0)
        valid = y != 255
        confusion += torch.bincount((y[valid]*8+p[valid]), minlength=64).reshape(8, 8)
    if distributed:
        dist.all_reduce(confusion)
    iou = confusion.diag() / (confusion.sum(0)+confusion.sum(1)-confusion.diag()).clamp_min(1)
    return iou.mean().item(), iou.tolist()


def save_inference(path, model, step, score, args):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save({'model': state, 'config': model.config, 'step': step, 'local_miou': score,
                'args': vars(args)}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def synchronize_batchnorm(model, world):
    if world < 2:
        return
    for name, buffer in model.named_buffers():
        if name.endswith(('running_mean', 'running_var')):
            dist.all_reduce(buffer)
            buffer.div_(world)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='dino_a')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--encoder-lr', type=float, default=3e-5)
    ap.add_argument('--head-lr', type=float, default=3e-4)
    ap.add_argument('--layer-decay', type=float, default=.92)
    ap.add_argument('--drop-path', type=float, default=0.)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--weight-decay', type=float, default=.03)
    ap.add_argument('--dice', type=float, default=.5)
    ap.add_argument('--lovasz', type=float, default=0.)
    ap.add_argument('--focal-gamma', type=float, default=0.)
    ap.add_argument('--ohem', type=float, default=0.)
    ap.add_argument('--class-weights', default='')
    ap.add_argument('--boundary-weight', type=float, default=0.)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--save-every', type=int, default=1000)
    ap.add_argument('--keep-every', type=int, default=0)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--all-data', action='store_true')
    ap.add_argument('--resume', default='')
    ap.add_argument('--channels', type=int, default=192)
    ap.add_argument('--variant', default='sat_dpt')
    ap.add_argument('--decoder', choices=['dpt', 'uper'], default='dpt')
    ap.add_argument('--cls-context', action='store_true')
    ap.add_argument('--object-context', action='store_true')
    ap.add_argument('--refine', action='store_true')
    ap.add_argument('--refine-only', action='store_true')
    ap.add_argument('--refine-lr-multiplier', type=float, default=1.)
    ap.add_argument('--regions', action='store_true')
    ap.add_argument('--region-prompt', action='store_true')
    ap.add_argument('--geography', action='store_true')
    ap.add_argument('--input-gsd', type=float, default=0.)
    ap.add_argument('--regional-head', action='store_true')
    ap.add_argument('--freeze-encoder', action='store_true')
    ap.add_argument('--freeze-bn', action='store_true')
    ap.add_argument('--deep-cnn', action='store_true')
    ap.add_argument('--full-val', action='store_true')
    ap.add_argument('--val-tta', type=int, choices=[1,2,4,8], default=1)
    ap.add_argument('--ema', type=float, default=.999)
    ap.add_argument('--scale-min', type=float, default=.6)
    ap.add_argument('--scale-max', type=float, default=1.8)
    ap.add_argument('--rare-prob', type=float, default=.25)
    ap.add_argument('--region-prob', type=float, default=0.)
    ap.add_argument('--rotate-prob', type=float, default=0.)
    ap.add_argument('--whole-prob', type=float, default=0.)
    ap.add_argument('--color-strength', type=float, default=.2)
    ap.add_argument('--cutmix', type=float, default=0.)
    ap.add_argument('--label-smoothing', type=float, default=0.)
    ap.add_argument('--grad-clip', type=float, default=5.)
    ap.add_argument('--pseudo-root', default='')
    ap.add_argument('--teacher-config', default='')
    ap.add_argument('--distill', type=float, default=.5)
    ap.add_argument('--distill-confidence', type=float, default=.6)
    ap.add_argument('--distill-ignore-classes', default='')
    ap.add_argument('--max-seconds', type=int, default=13800)
    ap.add_argument('--grad-accum', type=int, default=1,
                    help='Data-parallel processes emulated on one GPU by gradient accumulation.')
    ap.add_argument('--stop-step', type=int, default=0,
                    help='Stop after this update; the learning-rate schedule still follows --steps.')
    ap.add_argument('--deterministic', type=int, choices=[0, 1], default=1)
    args = ap.parse_args()
    distill_ignore = [int(s)-1 for s in args.distill_ignore_classes.split(',') if s]
    assert all(0 <= cl < 8 for cl in distill_ignore)
    rank, world, local = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('LOCAL_RANK', 0))
    torch.set_num_threads(6)
    torch.cuda.set_device(local)
    configure_determinism(bool(args.deterministic))
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda', local)
    class_weights=None
    if args.class_weights:
        class_weights=torch.tensor([float(v) for v in args.class_weights.split(',')],device=device)
        assert class_weights.shape==(8,) and (class_weights>0).all()
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    torch.manual_seed(args.seed)
    random.seed(args.seed+rank)
    np.random.seed(args.seed+rank)
    started = time.monotonic()
    train_paths, val_paths = get_split()
    regions = sorted(set(p.stem.rsplit('_', 1)[0] for p in train_paths+val_paths)) if args.regions or args.geography or args.regional_head or args.region_prompt else None
    geography = json.loads(Path('geo_stats.json').read_text()) if args.geography else None
    native_scales,gsd_regions={},{}
    if args.input_gsd:
        from collections import defaultdict
        from geo_context import resolution_scale
        assert args.full_val
        metas=json.loads(Path('geo_tiles.json').read_text())
        regional=defaultdict(list)
        for path in train_paths+(val_paths if args.all_data else []):
            meta=metas.get(path.stem)
            if meta:regional[path.stem.rsplit('_',1)[0]].append(meta['resolution'])
        gsd_regions={r:float(np.median(values)) for r,values in regional.items()}
        native_scales={name:resolution_scale(meta,name.rsplit('_',1)[0],args.input_gsd,gsd_regions) for name,meta in metas.items()}
    if args.geography:
        assert args.full_val, 'Geographic models use full-tile local validation.'
    model = create_model(pretrained=not bool(args.resume), channels=args.channels, variant=args.variant, regions=regions, geography=geography, drop_path=args.drop_path, regional_head=args.regional_head, deep_cnn=args.deep_cnn, decoder=args.decoder, cls_context=args.cls_context, refine=args.refine, input_gsd=args.input_gsd, gsd_regions=gsd_regions,region_prompt=args.region_prompt,object_context=args.object_context).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(state['model'], strict=False)
        assert all(k.startswith(('region_', 'geo_', 'regional_head.', 'detail16.', 'detail32.', 'detail_proj16.', 'detail_proj32.', 'cls_context.', 'refine_', 'ocr_')) for k in missing), missing
        assert not unexpected, unexpected
        del state
    if args.freeze_encoder:
        model.encoder.requires_grad_(False)
    if args.refine_only:
        assert args.refine
        for name,parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('refine_'))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    teacher = None
    if args.teacher_config:
        from teacher_distill import TeacherEnsemble, distillation_loss
        teacher = TeacherEnsemble(args.teacher_config, device, regions, args.all_data)
    # Lower layers use smaller learning rates to preserve the pretrained representation.
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('encoder.'):
            if args.variant.startswith('resnet'):
                depth = 24
            elif '.layer.' in name:
                depth = int(name.split('.layer.')[1].split('.')[0]) + 1
            elif name.startswith(('encoder.norm.', 'encoder.layernorm.')):
                depth = 24
            else:
                depth = 0
            lr = args.encoder_lr * args.layer_decay ** (24-depth)
        elif name.startswith('regional_head.'):
            lr = args.head_lr*5
        elif name.startswith('region_prompt.'):
            lr = args.head_lr*10
        elif name.startswith('ocr_'):
            lr = args.head_lr*4
        elif name.startswith('refine_'):
            lr = args.head_lr*args.refine_lr_multiplier
        elif name.startswith(('detail_stem.', 'detail4.', 'detail8.', 'detail16.', 'detail32.')):
            lr = args.head_lr * .25
        else:
            lr = args.head_lr
        wd = args.weight_decay if p.ndim > 1 and not name.endswith('bias') else 0.
        key = (lr, wd)
        groups.setdefault(key, []).append(p)
    optimizer = torch.optim.AdamW([{'params': params, 'lr': lr, 'base_lr': lr, 'weight_decay': wd}
                                  for (lr, wd), params in groups.items()], fused=True)
    net = DDP(model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True) if world > 1 else model
    if args.all_data:
        train_paths = sorted(train_paths + val_paths)
    if args.pseudo_root:
        pseudo_paths = sorted((Path(args.pseudo_root)/'images').glob('*.tif'))
        assert pseudo_paths and (Path(args.pseudo_root)/'labels').is_dir()
        usable_file = Path(args.pseudo_root)/'usable.json'
        if usable_file.exists():
            usable = set(json.loads(usable_file.read_text()))
            pseudo_paths = [p for p in pseudo_paths if p.stem in usable]
        train_paths += pseudo_paths
    if rank == 0:
        Path('weights').mkdir(exist_ok=True)
        Path('logs').mkdir(exist_ok=True)
        Path('logs/local_split.json').write_text(json.dumps([p.stem for p in val_paths]))
        print(json.dumps({'args': vars(args), 'train_tiles': len(train_paths), 'val_tiles': len(val_paths), 'world': world}), flush=True)
    ds = CropDataset(train_paths, args.steps * args.batch_size, args.crop, args.seed+rank*10000,
                     scale_min=args.scale_min, scale_max=args.scale_max, rare_prob=args.rare_prob, regions=regions,
                     rotate_prob=args.rotate_prob, geography=geography, whole_prob=args.whole_prob,
                     color_strength=args.color_strength,native_scales=native_scales,region_prob=args.region_prob)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0, prefetch_factor=3 if args.workers else None)
    val_loader = DataLoader(ValidationCrops(val_paths[rank::world], crop=args.crop, regions=regions), batch_size=args.batch_size,
                            num_workers=2, pin_memory=True)
    if args.full_val:
        val_loader = DataLoader(ValidationTiles(val_paths[rank::world], geography=geography or args.input_gsd), batch_size=1, num_workers=2, pin_memory=True)
    model.train()
    if args.refine_only or args.freeze_bn:
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
    ema_state, model_state = ema.state_dict(), model.state_dict()
    ema_float = [v for v in ema_state.values() if v.is_floating_point()]
    model_float = [v for v in model_state.values() if v.is_floating_point()]
    best, score = -1., -1.
    log = open(f'logs/{args.name}.jsonl', 'a') if rank == 0 else None
    rolling = []
    emulator = RankEmulator(args.grad_accum, ds, dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                                                     persistent_workers=args.workers > 0,
                                                     prefetch_factor=3 if args.workers else None),
                            args.seed, model, ema)
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rank_losses = []
        for emulated_rank in range(emulator.ranks):
            batch = emulator.next_batch(emulated_rank)
            with emulator.rank(emulated_rank):
                x, y = batch[:2]
                region_ids = batch[2].to(device) if len(batch) >= 3 else None
                geo_context = batch[3].to(device) if len(batch) == 4 else None
                if step <= args.warmup:
                    factor = .05+.95*step/max(1, args.warmup)
                else:
                    progress = (step-args.warmup)/max(1, args.steps-args.warmup)
                    factor = .05+.95*.5*(1+math.cos(math.pi*progress))
                for g in optimizer.param_groups:
                    g['lr'] = g['base_lr']*factor
                x = x.to(device, non_blocking=True).float().div_(255)
                y = y.to(device, non_blocking=True)
                if args.cutmix and random.random() < args.cutmix:
                    side = int(args.crop*math.sqrt(random.uniform(.15, .5)))
                    top, left = random.randrange(args.crop-side+1), random.randrange(args.crop-side+1)
                    permutation = torch.randperm(x.shape[0], device=device)
                    x[:, :, top:top+side, left:left+side] = x[permutation, :, top:top+side, left:left+side]
                    y[:, top:top+side, left:left+side] = y[permutation, top:top+side, left:left+side]
                    if region_ids is not None:
                        region_ids = torch.zeros_like(region_ids)
                    if geo_context is not None:
                        geo_context = torch.zeros_like(geo_context)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    teacher_probability = teacher.predict(x, region_ids) if teacher is not None else None
                    logits, auxiliary = net(x, region_ids, geo_context) if geo_context is not None else net(x, region_ids)
                    loss = segmentation_loss(logits, y, args.dice, args.label_smoothing, args.focal_gamma, args.ohem,class_weights,args.boundary_weight)
                    if teacher is not None:
                        loss = loss + args.distill * distillation_loss(logits, teacher_probability, args.distill_confidence,distill_ignore)
                    if args.lovasz:
                        loss = loss + args.lovasz*lovasz_loss(logits, y)
                    small_y = F.interpolate(y[:, None].float(), auxiliary.shape[-2:], mode='nearest')[:, 0].long()
                    loss = loss + .3*segmentation_loss(auxiliary, small_y, args.dice, args.label_smoothing,class_weights=class_weights)
                (loss / emulator.ranks).backward()
            rank_losses.append(loss.detach())
        loss = rank_losses[0]
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        with torch.no_grad():
            decay = min(args.ema, (1+step)/(10+step))
            torch._foreach_lerp_(ema_float, model_float, 1-decay)
            for k, v in ema_state.items():
                if not v.is_floating_point():
                    v.copy_(model_state[k])
        emulator.update_ema(decay)
        rolling.append(loss.detach())
        if step % 50 == 0:
            avg = torch.stack(rolling).mean().item()
            rolling.clear()
            if rank == 0:
                record = dict(step=step, loss=round(avg, 5), grad=round(float(norm), 3),
                              lr=round(args.head_lr*factor, 8), seconds=round(time.monotonic()-started, 1))
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record)+'\n'); log.flush()
        validate = step % args.eval_every == 0 or step == args.steps
        if validate:
            emulator.synchronize_batchnorm()
            if args.full_val:
                score, ious = evaluate_full(ema, val_loader, device, world > 1, args.crop, whole=args.whole_prob >= .5, tta=args.val_tta)
                raw_score, raw_ious = evaluate_full(model, val_loader, device, world > 1, args.crop, whole=args.whole_prob >= .5, tta=args.val_tta)
            else:
                score, ious = evaluate(ema, val_loader, device, world > 1)
                raw_score, raw_ious = evaluate(model, val_loader, device, world > 1)
            model.train()
            if args.refine_only or args.freeze_bn:
                for module in model.modules():
                    if isinstance(module,torch.nn.BatchNorm2d):module.eval()
            if rank == 0:
                record = dict(step=step, local_miou=score, iou=ious, raw_miou=raw_score,
                              raw_iou=raw_ious, all_data=args.all_data, seconds=round(time.monotonic()-started, 1))
                print(json.dumps(record), flush=True); log.write(json.dumps(record)+'\n'); log.flush()
                if score > best:
                    best = score
                    save_inference(f'weights/{args.name}_best.pt', ema, step, score, args)
                if raw_score > best:
                    best = raw_score
                    save_inference(f'weights/{args.name}_best.pt', model, step, raw_score, args)
        stop = time.monotonic()-started > args.max_seconds
        stop_tensor = torch.tensor(int(stop), device=device)
        if world > 1:
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
        stop = bool(stop_tensor.item())
        stop = stop or (args.stop_step > 0 and step >= args.stop_step)
        if rank == 0 and (step % args.save_every == 0 or step == args.steps or stop):
            save_inference(f'weights/{args.name}_last.pt', ema, step, score, args)
            save_inference(f'weights/{args.name}_raw.pt', model, step, raw_score if validate else -1, args)
            if args.keep_every and step % args.keep_every == 0:
                save_inference(f'weights/{args.name}_{step}.pt', ema, step, score, args)
        if world > 1 and (validate or step % args.save_every == 0 or stop):
            dist.barrier()
        if stop:
            break
    if rank == 0:
        print(f'Finished {args.name}, best local mIoU={best:.5f}, seconds={time.monotonic()-started:.1f}', flush=True)
        log.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
