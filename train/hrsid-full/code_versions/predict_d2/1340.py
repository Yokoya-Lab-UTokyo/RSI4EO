"""Multi-GPU inference and COCO-compressed instance masks."""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from pycocotools import mask as mask_utils
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.layers.mask_ops import paste_masks_in_image
from d2_model import load_config


def encode(mask):
    rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {'size': [int(x) for x in rle['size']], 'counts': rle['counts'].decode('ascii')}


@torch.inference_mode()
def worker(rank, world, args, paths):
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load_config(args.config)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_thresh
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = args.nms_thresh
    cfg.TEST.DETECTIONS_PER_IMAGE = 150
    model = build_model(cfg)
    DetectionCheckpointer(model).load(args.weights)
    model.eval()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw) if args.raw else None
    if raw:
        raw.mkdir(parents=True, exist_ok=True)
    paths = paths[rank::world]
    started = time.time()
    for begin in range(0, len(paths), args.batch):
        batch_paths = paths[begin:begin+args.batch]
        inputs, shapes = [], []
        for p in batch_paths:
            im = cv2.imread(str(p))[:, :, ::-1]
            h, w = im.shape[:2]
            scale = args.size / min(h, w)
            resized = cv2.resize(im, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_LINEAR)
            inputs.append({'image': torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).cuda(), 'height': h, 'width': w})
            shapes.append((h, w, resized.shape[0], resized.shape[1]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = model.inference(inputs, do_postprocess=False)
        for p, result, (h,w,rh,rw) in zip(batch_paths, outputs, shapes):
            boxes = result.pred_boxes.tensor.float()
            boxes[:, [0,2]] *= w/rw
            boxes[:, [1,3]] *= h/rh
            scores = result.scores.float()
            probs = result.pred_masks[:,0].float()
            if raw:
                np.savez_compressed(raw / (p.stem+'.npz'), boxes=boxes.cpu().numpy(), scores=scores.cpu().numpy(), masks=probs.cpu().numpy().astype(np.float16), shape=np.array([h,w]))
            if args.raw_only:
                continue
            masks = paste_masks_in_image(probs, boxes, (h,w), threshold=args.mask_thresh).cpu().numpy()
            instances = []
            for s,m in zip(scores.cpu().tolist(), masks):
                if m.any():
                    instances.append({'score': min(1., max(0., float(s))), 'rle': encode(m)})
                if len(instances) >= 100:
                    break
            file = out / (p.stem+'.json')
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps({'instances': instances}))
            os.replace(tmp, file)
        if begin % (args.batch*10) == 0 or begin+args.batch >= len(paths):
            print(f'GPU {rank}: {min(begin+args.batch,len(paths))}/{len(paths)} images in {time.time()-started:.1f}s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--annotations', default='')
    p.add_argument('--size', type=int, default=1024)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--gpus', type=int, default=4)
    p.add_argument('--raw', default='')
    p.add_argument('--raw-only', action='store_true')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--score-thresh', type=float, default=0.01)
    p.add_argument('--nms-thresh', type=float, default=0.5)
    p.add_argument('--mask-thresh', type=float, default=0.5)
    args = p.parse_args()
    if args.annotations:
        paths = [Path(args.input)/x['file_name'] for x in json.load(open(args.annotations))['images']]
    else:
        paths = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png','.tif','.tiff'])
    if args.limit:
        paths = paths[:args.limit]
    world = min(args.gpus, torch.cuda.device_count())
    if world == 1:
        worker(0, 1, args, paths)
    else:
        mp.spawn(worker, args=(world,args,paths), nprocs=world, join=True)


if __name__ == '__main__':
    main()
