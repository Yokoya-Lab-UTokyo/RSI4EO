"""Multi-GPU height-map inference; outputs are uint16 decimetres."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from canopy_model import build_model
from dataset import read_tif
from predict_ops import predict_view


class Tiles(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        x = read_tif(self.paths[i]).transpose(2,0,1).copy()
        return torch.from_numpy(x), self.paths[i].stem


def write_map(path, arr):
    ok = cv2.imwrite(str(path), arr, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise RuntimeError(f'Could not write {path}')


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--config', default='configs/inference.json')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.cuda.set_device(args.rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda',args.rank)
    config = json.loads(Path(args.config).read_text())
    models = []
    for spec in config['models']:
        ck = torch.load(spec['path'], map_location='cpu', weights_only=False)
        model = build_model(ck.get('args', {}).get('arch', 'dino_r18'), pretrained=False)
        model.load_state_dict(ck.get('model', ck), strict=True)
        model.to(device).eval()
        models.append((model, spec))
    paths = sorted(Path(args.input).glob('*.tif'))[args.rank::args.world]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(Tiles(paths),batch_size=args.batch,num_workers=6,pin_memory=True,persistent_workers=True)
    start, done = time.monotonic(), 0
    tta = config.get('tta', 1)
    pending = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for xx, names in loader:
            x = xx.to(device, non_blocking=True).float()/255.
            h,w=x.shape[-2:]
            x = F.pad(x,(0,-w%32,0,-h%32),mode='reflect')
            total, denominator = None, 0
            for model, spec in models:
                views=spec.get('views',config.get('views',[{'tta':tta}]))
                for view in views:
                    weight=spec.get('weight',1.)*view.get('weight',1.)
                    pred=predict_view(model,x,view)
                    total = pred*weight if total is None else total+pred*weight
                    denominator += weight
            y = total[:,:h,:w]/denominator
            y = y*config.get('scale',1.)+config.get('offset',0.)
            arr = (y.clamp(0,60)*10).round().to(torch.int16).cpu().numpy().astype(np.uint16)
            for name, a in zip(names,arr):
                pending.append(pool.submit(write_map, out/(name+'.png'),a.copy()))
            if len(pending)>64:
                for f in pending:
                    f.result()
                pending=[]
            done += len(names)
            if done % 128 < args.batch:
                print(f'GPU {args.rank}: {done}/{len(paths)} tiles, {time.monotonic()-start:.1f}s',flush=True)
        for f in pending:
            f.result()
    print(f'GPU {args.rank}: finished {done} tiles in {time.monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':
    main()
