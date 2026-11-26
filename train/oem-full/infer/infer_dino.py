"""Multi-GPU sliding-window neural segmentation with overlap blending and D4 TTA."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from dino_model import load_model


def positions(length, crop, stride):
    points = list(range(0, max(length-crop, 0)+1, stride))
    if points[-1] != length-crop:
        points.append(length-crop)
    return points


def transform(x, k):
    if k >= 4:
        x = x.flip(-1)
    return x.rot90(k % 4, (-2, -1))


def untransform(x, k):
    x = x.rot90(-(k % 4), (-2, -1))
    return x.flip(-1) if k >= 4 else x


@torch.inference_mode()
def rotate_image(x,angle,output_size=None):
    """Rotate a square tensor; caller pads before rotation to retain all source pixels."""
    batch=x[None] if x.ndim==3 else x
    h,w=batch.shape[-2:]
    size=output_size or h
    theta=math.radians(angle)
    matrix=torch.tensor([[math.cos(theta),-math.sin(theta),0.],
                         [math.sin(theta), math.cos(theta),0.]],device=x.device,dtype=torch.float32)
    matrix=matrix[None].expand(len(batch),-1,-1)
    grid=F.affine_grid(matrix,(len(batch),batch.shape[1],size,size),align_corners=False)
    result=F.grid_sample(batch,grid,mode='bilinear',padding_mode='reflection',align_corners=False)
    return result[0] if x.ndim==3 else result


@torch.inference_mode()
def rotated_predict(model,image,crop,stride,tta,batch_size,region,angle):
    h,w=image.shape[-2:]
    side=round(math.ceil(math.hypot(h,w)/32)*32)
    top,left=(side-h)//2,(side-w)//2
    padding=(left,side-w-left,top,side-h-top)
    mode='reflect' if max(padding[:2])<w and max(padding[2:])<h else 'replicate'
    padded=F.pad(image,padding,mode=mode)
    rotated=rotate_image(padded,angle)
    probabilities=tiled_predict(model,rotated,crop,stride,tta,batch_size,region)
    restored=rotate_image(probabilities,-angle)
    return restored[:,top:top+h,left:left+w]


@torch.inference_mode()
def whole_predict(model, image, size=1024, tta=4, region=None, geo_meta=None):
    h, w = image.shape[-2:]
    side = max(h, w)
    mode = 'reflect' if side-h < h and side-w < w else 'replicate'
    padded = F.pad(image, (0, side-w, 0, side-h), mode=mode)
    x = F.interpolate(padded[None], size=(size, size), mode='bilinear', align_corners=False)
    region_ids = torch.tensor([model.region_to_id.get(region, 0)], device=image.device) if model.regions else None
    geo = None
    if getattr(model, 'geography', None):
        from geo_context import geo_vector
        geo = torch.from_numpy(geo_vector(geo_meta, model.geography, region, w/2, h/2, size/side)[None]).to(image.device)
    transforms = [0] if tta == 1 else ([0, 4] if tta == 2 else list(range(tta)))
    prob = None
    for k in transforms:
        with torch.autocast('cuda', dtype=getattr(model, 'amp_dtype', torch.bfloat16)):
            logits = model(transform(x, k), region_ids, geo) if geo is not None else model(transform(x, k), region_ids)
        p = untransform(logits.float() if getattr(model, 'average_logits', False) else logits.float().softmax(1), k)
        prob = p if prob is None else prob+p
    prob /= len(transforms)
    if getattr(model, 'average_logits', False):
        prob = prob.softmax(1)
    return F.interpolate(prob, size=(side, side), mode='bilinear', align_corners=False)[0, :, :h, :w]


@torch.inference_mode()
def tiled_predict(model, image, crop=512, stride=384, tta=4, batch_size=12, region=None, geo_meta=None, image_scale=1.):
    h, w = image.shape[-2:]
    ph, pw = max(crop, h), max(crop, w)
    # Replication also supports unusually small images without reflect-padding limits.
    if ph != h or pw != w:
        mode = 'reflect' if ph-h < h and pw-w < w else 'replicate'
        image = F.pad(image, (0, pw-w, 0, ph-h), mode=mode)
    coords = [(y, x) for y in positions(ph, crop, stride) for x in positions(pw, crop, stride)]
    pred = torch.zeros((8, ph, pw), device=image.device, dtype=torch.float32)
    count = torch.zeros((ph, pw), device=image.device, dtype=torch.float32)
    axis = torch.linspace(-1, 1, crop, device=image.device)
    weight = torch.exp(-3*(axis[:, None]**2+axis[None, :]**2)).clamp_min(.02)
    transforms = [0] if tta == 1 else ([0, 4] if tta == 2 else list(range(tta)))
    for start in range(0, len(coords), batch_size):
        these = coords[start:start+batch_size]
        patches = torch.stack([image[:, y:y+crop, x:x+crop] for y, x in these])
        region_ids = torch.full((len(these),), model.region_to_id.get(region, 0), device=image.device, dtype=torch.long) if model.regions else None
        geo = None
        if getattr(model, 'geography', None):
            from geo_context import geo_vector
            vectors = [geo_vector(geo_meta, model.geography, region, (x+crop/2)/image_scale,
                                  (y+crop/2)/image_scale, image_scale) for y, x in these]
            geo = torch.from_numpy(np.stack(vectors)).to(image.device)
        probs = None
        for k in transforms:
            with torch.autocast('cuda', dtype=getattr(model, 'amp_dtype', torch.bfloat16)):
                logits = model(transform(patches, k), region_ids, geo) if geo is not None else model(transform(patches, k), region_ids)
            p = untransform(logits.float() if getattr(model, 'average_logits', False) else logits.float().softmax(1), k)
            probs = p if probs is None else probs+p
        probs.mul_(1/len(transforms))
        for p, (y, x) in zip(probs, these):
            pred[:, y:y+crop, x:x+crop] += p*weight
            count[y:y+crop, x:x+crop] += weight
    pred = (pred/count.clamp_min(1e-6))[:, :h, :w]
    return pred.softmax(0) if getattr(model, 'average_logits', False) else pred


@torch.inference_mode()
def predict_image(models, image, config, region=None, geo_meta=None):
    height, width = image.shape[-2:]
    result, total_weight = None, 0.
    geometric = config.get('ensemble_mode', 'arithmetic') == 'geometric'
    for model, spec in models:
        model_result = None
        model_image=image
        if spec.get('brightness',1.) != 1. or spec.get('gamma',1.) != 1.:
            model_image=(image.pow(spec.get('gamma',1.))*spec.get('brightness',1.)).clamp(0,1)
        crop = spec.get('crop', config.get('crop', 512))
        stride = spec.get('stride', config.get('stride', crop*3//4))
        scales = spec.get('scales', config.get('scales', [1.0]))
        tta = spec.get('tta', config.get('tta', 4))
        scale_weights = spec.get('scale_weights', [1.0]*len(scales))
        scale_tta = spec.get('scale_tta', [tta]*len(scales))
        scale_crops = spec.get('scale_crops', [crop]*len(scales))
        scale_strides = spec.get('scale_strides', [stride]*len(scales))
        assert len(scales) == len(scale_weights) == len(scale_tta) == len(scale_crops) == len(scale_strides)
        assert all(c > 0 and 0 < s <= c for c, s in zip(scale_crops, scale_strides))
        assert sum(scale_weights) > 0 and all(v >= 0 for v in scale_weights)
        for scale, scale_weight, view_count, view_crop, view_stride in zip(scales, scale_weights, scale_tta, scale_crops, scale_strides):
            weight = scale_weight/sum(scale_weights)
            if getattr(model,'input_gsd',0):
                from geo_context import resolution_scale
                scale *= resolution_scale(geo_meta,region,model.input_gsd,model.gsd_regions)
            if spec.get('mode') == 'whole':
                size = round(spec.get('whole_size', crop)*scale/32)*32
                p = whole_predict(model, model_image, size=size, tta=view_count, region=region, geo_meta=geo_meta)
            else:
                scaled = model_image if scale == 1 else F.interpolate(model_image[None], size=(max(16, round(height*scale)), max(16, round(width*scale))), mode='bilinear', align_corners=False)[0]
                if spec.get('angle'):
                    assert not getattr(model,'geography',None), 'Rotated inference supports visual/region models.'
                    p=rotated_predict(model,scaled,view_crop,view_stride,view_count,config.get('batch_size',12),region,spec['angle'])
                else:
                    margin = int(spec.get('padding', 0))
                    if margin:
                        assert margin > 0 and not getattr(model, 'geography', None)
                        sh, sw = scaled.shape[-2:]
                        padding_mode = 'reflect' if margin < min(sh, sw) else 'replicate'
                        padded = F.pad(scaled, (margin, margin, margin, margin), mode=padding_mode)
                        p = tiled_predict(model, padded, view_crop, view_stride, view_count, config.get('batch_size', 12), region, geo_meta, scale)
                        p = p[:, margin:margin+sh, margin:margin+sw]
                    else:
                        p = tiled_predict(model, scaled, view_crop, view_stride, view_count, config.get('batch_size', 12), region, geo_meta, scale)
                if p.shape[-2:] != (height, width):
                    p = F.interpolate(p[None], size=(height, width), mode='bilinear', align_corners=False)[0]
            model_result = p*weight if model_result is None else model_result.add_(p, alpha=weight)
        model_weight = float(spec.get('weight', 1.0))
        if 'class_weights' in spec:
            class_weights = torch.tensor(spec['class_weights'], device=image.device)
            assert class_weights.shape == (8,) and (class_weights >= 0).all()
            model_weight = model_weight*class_weights[:, None, None]
        if geometric:
            model_result = model_result.clamp_min(1e-6).log()
        weighted_result = model_result*model_weight
        result = weighted_result if result is None else result.add_(weighted_result)
        total_weight += model_weight
    result = result/total_weight
    if geometric:
        return result.softmax(0)
    return result/result.sum(0).clamp_min(1e-8) if isinstance(total_weight, torch.Tensor) else result


def worker(rank, world, files, args, config):
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda', rank)
    models, loaded = [], {}
    for spec in config['models']:
        precision = spec.get('amp_dtype', config.get('amp_dtype', 'bfloat16'))
        average_logits = spec.get('average_logits', config.get('average_logits', False))
        key = (str(Path(spec['path']).resolve()), precision, average_logits)
        if key not in loaded:
            model = load_model(spec['path'], device)
            model.amp_dtype = torch.float16 if precision == 'float16' else torch.bfloat16
            model.average_logits = average_logits
            loaded[key] = model
        models.append((loaded[key], spec))
    subset = files[rank::world]
    started = time.monotonic()
    for i, path in enumerate(subset):
        array = np.asarray(Image.open(path).convert('RGB')).copy()
        image = torch.from_numpy(array.transpose(2, 0, 1)).to(device).float().div_(255)
        meta = None
        if any(getattr(model, 'geography', None) or getattr(model,'input_gsd',0) for model, spec in models):
            from geo_context import read_geo
            meta = read_geo(path)
        probs = predict_image(models, image, config, Path(path).stem.rsplit('_', 1)[0], meta)
        if 'class_bias' in config:
            bias = torch.tensor(config['class_bias'], device=device)[:, None, None]
            probs *= bias
        mask = (probs.argmax(0)+1).byte().cpu().numpy()
        if args.pseudo_thresholds:
            thresholds = torch.tensor(json.loads(args.pseudo_thresholds), device=device)
            confidence, label = probs.max(0)
            keep = (confidence >= thresholds[label]).cpu().numpy()
            mask[~keep] = 0
        Image.fromarray(mask, mode='L').save(Path(args.output)/(Path(path).stem+'.png'))
        if args.prob_output:
            np.save(Path(args.prob_output)/(Path(path).stem+'.npy'), probs.half().cpu().numpy())
        if (i+1) % 10 == 0 or i+1 == len(subset):
            print(f'GPU {rank}: {i+1}/{len(subset)} masks; {time.monotonic()-started:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--config', default='inference.json')
    ap.add_argument('--file-list', default='')
    ap.add_argument('--prob-output', default='')
    ap.add_argument('--pseudo-thresholds', default='')
    ap.add_argument('--require-holdout-models', action='store_true',
                    help='Reject all-label checkpoints during independent local comparisons.')
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.require_holdout_models:
        for spec in config['models']:
            checkpoint=torch.load(spec['path'],map_location='cpu',weights_only=False,mmap=True)
            assert checkpoint.get('args',{}).get('all_data') is False, spec['path']
            del checkpoint
    files = sorted(str(p) for p in Path(args.input).iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    if args.file_list:
        names = set(json.loads(Path(args.file_list).read_text()))
        files = [p for p in files if Path(p).stem in names]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    if args.prob_output:
        Path(args.prob_output).mkdir(parents=True, exist_ok=True)
    world = min(torch.cuda.device_count(), config.get('gpus', 4), len(files))
    if world == 0:
        if files:
            raise RuntimeError('CUDA GPUs are required')
        return
    if world == 1:
        worker(0, 1, files, args, config)
    else:
        mp.spawn(worker, args=(world, files, args, config), nprocs=world, join=True)
    print(f'Wrote {len(files)} masks.', flush=True)


if __name__ == '__main__':
    main()
