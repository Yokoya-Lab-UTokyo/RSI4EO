"""Offline distributed training, always invoked through a four-hour timeout."""
import argparse
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetMapper, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.data import transforms as T
from detectron2.modeling import build_model
from detectron2.utils.events import EventStorage
from detectron2.utils.logger import setup_logger
from d2_model import make_config, load_config


class GammaAug(T.Augmentation):
    def get_transform(self, image):
        if np.random.rand() < 0.5:
            return T.NoOpTransform()
        gamma = np.random.uniform(0.75, 1.3)
        gain = np.random.uniform(0.85, 1.15)
        table = np.clip((np.arange(256, dtype=np.float32) / 255.) ** gamma * 255. * gain, 0, 255).astype(np.uint8)
        return GammaTransform(table)


class GammaTransform(T.Transform):
    def __init__(self, table):
        super().__init__()
        self.table = table
    def apply_image(self, image):
        return cv2.LUT(image, self.table)
    def apply_coords(self, coords):
        return coords
    def apply_segmentation(self, seg):
        return seg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='r50_split')
    p.add_argument('--split', default='train')
    p.add_argument('--iters', type=int, default=10000)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--backbone-lr', type=float, default=0.5)
    p.add_argument('--depth', type=int, default=50)
    p.add_argument('--mask-size', type=int, default=56)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init', default='weights/r50_imagenet.pkl')
    p.add_argument('--config', default='')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--sizes', default='768,896,1024,1152')
    p.add_argument('--max-seconds', type=int, default=13800)
    p.add_argument('--ema', type=float, default=0)
    p.add_argument('--hybrid', action='store_true')
    p.add_argument('--dino-kind',default='sat',choices=['sat','dinov2'])
    p.add_argument('--dino-freeze', type=int, default=18)
    p.add_argument('--dino-lr', type=float, default=0.1)
    p.add_argument('--fusion-lr', type=float, default=1.)
    p.add_argument('--fusion-scale', type=float, default=0.)
    p.add_argument('--crop-size', type=int, default=0)
    p.add_argument('--crop-prob', type=float, default=.75)
    p.add_argument('--grow-r101',action='store_true')
    p.add_argument('--raster-boxes',action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=20))
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    out = Path('weights') / args.name
    out.mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(out), distributed_rank=rank)
    cfg = load_config(args.config) if args.config else make_config(args.depth, args.mask_size)
    if args.grow_r101:
        assert not args.hybrid
        cfg.MODEL.RESNETS.DEPTH=101
    cfg.MODEL.WEIGHTS = args.init
    if args.hybrid:
        import dino_backbone
        cfg.MODEL.BACKBONE.NAME = 'build_dino_hybrid_fpn'
        cfg.MODEL.DINO_FREEZE = args.dino_freeze
        cfg.MODEL.DINO_FIXED_FUSION = args.fusion_scale
        cfg.MODEL.DINO_KIND = args.dino_kind
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(int(x) for x in args.sizes.split(','))
    cfg.INPUT.MAX_SIZE_TRAIN = max(cfg.INPUT.MIN_SIZE_TRAIN)
    if args.crop_size or args.raster_boxes:
        cfg.INPUT.MASK_FORMAT = 'bitmask'
    cfg.DATASETS.TRAIN = ('hrs_train',)
    cfg.DATASETS.TEST = ()
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.OUTPUT_DIR = str(out)
    register_coco_instances('hrs_train', {}, str(Path('splits') / (args.split + '.json')), '/app/data/train/images')
    if rank == 0:
        (out / 'config.yaml').write_text(cfg.dump())
        (out / 'args.json').write_text(json.dumps(vars(args), indent=2))
    model = build_model(cfg)
    if args.grow_r101:
        from d2_model import initialize_grown_r101
        missing=initialize_grown_r101(model,args.init)
        if rank==0:print(f'Grew R50 detector to R101: {len(missing)} added parameters/buffers',flush=True)
    elif args.hybrid and args.init.endswith('.pth'):
        state = torch.load(args.init,map_location='cpu',weights_only=False)['model']
        if not any('bottom_up.cnn.' in k for k in state):
            state = {k.replace('backbone.bottom_up.','backbone.bottom_up.cnn.'):v for k,v in state.items()}
        missing,unexpected=model.load_state_dict(state,strict=False)
        if rank==0:print(f'Initialized hybrid: {len(missing)} new parameters, {len(unexpected)} unexpected keys',flush=True)
    else:
        DetectionCheckpointer(model).load(args.init)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mul = args.backbone_lr if name.startswith('backbone.bottom_up') else 1.
        if 'bottom_up.dino.' in name:
            mul = args.dino_lr
        elif 'bottom_up.projections.' in name or 'bottom_up.gates' in name:
            mul = args.fusion_lr
        wd = 0.05 if p.ndim > 1 and 'norm' not in name else 0.
        key = (mul, wd)
        groups.setdefault(key, []).append(p)
    optimizer = torch.optim.AdamW([{'params': v, 'lr': args.lr*k[0], 'initial_lr': args.lr*k[0], 'weight_decay': k[1]} for k, v in groups.items()])
    base_model = model
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    augs = [T.RandomFlip(horizontal=True, vertical=False),
            T.RandomFlip(horizontal=False, vertical=True),
            T.RandomRotation(angle=[0, 90, 180, 270], sample_style='choice', expand=False)]
    if args.crop_size:
        augs.append(T.RandomApply(T.RandomCrop('absolute',(args.crop_size,args.crop_size)),prob=args.crop_prob))
    augs.extend([T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TRAIN,cfg.INPUT.MAX_SIZE_TRAIN,'choice'),GammaAug()])
    mapper = DatasetMapper(cfg, True, augmentations=augs,recompute_boxes=bool(args.crop_size or args.raster_boxes))
    loader = build_detection_train_loader(cfg, mapper=mapper)
    iterator = iter(loader)
    ema = None
    if args.ema > 0:
        ema = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    model.train()
    start = time.time()
    metrics = {}
    with EventStorage(0) as storage:
        for step in range(1, args.iters + 1):
            factor = min(1., step / 300.) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.iters)))
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * factor
            batch = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                losses = model(batch)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at {step}: {losses}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            if ema is not None:
                decay = min(args.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for k, v in base_model.state_dict().items():
                        if v.is_floating_point():
                            ema[k].lerp_(v.detach(), 1 - decay)
                        else:
                            ema[k].copy_(v)
            for k, v in losses.items():
                metrics[k] = metrics.get(k, 0.) + float(v.detach())
            storage.step()
            if step % 20 == 0 and rank == 0:
                entry = dict(step=step, elapsed=round(time.time()-start, 1), lr=optimizer.param_groups[0]['lr'], **{k: round(v/20, 5) for k,v in metrics.items()})
                print(json.dumps(entry), flush=True)
                with open(out / 'train.jsonl', 'a') as f:
                    f.write(json.dumps(entry)+'\n')
            if step % 20 == 0:
                metrics = {}
            should_stop = time.time()-start > args.max_seconds
            if world > 1:
                stop_tensor = torch.tensor(int(should_stop), device='cuda')
                dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                should_stop = bool(stop_tensor.item())
            if step % args.save_every == 0 or step == args.iters or should_stop:
                if rank == 0:
                    obj = {'model': base_model.state_dict(), 'iteration': step}
                    tmp = out / 'latest.tmp'
                    torch.save(obj, tmp)
                    os.replace(tmp, out / 'latest.pth')
                    if step % (args.save_every*2) == 0 or step == args.iters or should_stop:
                        torch.save(obj, out / f'model_{step:06d}.pth')
                    if ema is not None:
                        torch.save({'model': ema, 'iteration': step}, out / 'ema.tmp')
                        os.replace(out / 'ema.tmp', out / 'ema.pth')
                    print(f'Saved {out} at iteration {step}', flush=True)
                if world > 1:
                    dist.barrier()
            if should_stop:
                break
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
