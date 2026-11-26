"""Date-aligned, cloud-robust Sentinel-2 phenology features."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter

ORIGIN = datetime(2018, 9, 1)
GRID = np.arange(19, 410, 15, dtype=np.float32)
MEAN = np.array([400, 650, 650, 1000, 1900, 2400, 2700, 2700, 1900, 1200], np.float32)
SCALE = np.array([800, 900, 1100, 1100, 1300, 1400, 1500, 1500, 1300, 1200], np.float32)
TILES = ['t30uxv', 't31tfj', 't31tfm', 't32ulu']
N_TIME = len(GRID)
N_BANDS = 14
N_CHANNELS = N_TIME * N_BANDS

def make_features(raw, dates, quality_version=1):
    x = np.asarray(raw, dtype=np.float32)
    t = np.array([(datetime.strptime(str(d), '%Y%m%d') - ORIGIN).days for d in dates], np.float32)
    # Bright blue reflectance signals clouds. The NIR and total signal reject shadows
    # and atmospheric-correction failures. Soft weights retain bright bare fields.
    blue = gaussian_filter(x[:, 0], sigma=(0, 1, 1))
    nir = gaussian_filter(x[:, 6], sigma=(0, 1, 1))
    if quality_version==2:
        red=gaussian_filter(x[:,2],sigma=(0,1,1))
        whiteness=np.clip((blue/(np.maximum(red,0)+200)-.5)/.3,0,1)
        bright_nir=1/(1+np.exp(np.clip(-(nir-3000)/600,-40,40)))
        quality=np.exp(-np.maximum(blue-900,0)/750*whiteness*bright_nir)
    else:quality = np.exp(-np.maximum(blue - 700., 0.) / 600.)
    quality *= 1. / (1. + np.exp(np.clip(-(nir - 500.) / 180., -40, 40)))
    quality *= 1. / (1. + np.exp(np.clip(-(blue + 100.) / 100., -40, 40)))
    quality = np.maximum(quality, 1e-5)
    x = np.clip(x, -300, 9000)
    out = []
    for day in GRID:
        dt = np.abs(t - day)
        # A 12-day Gaussian core plus a small broad fallback bridges cloudy gaps.
        timeweight = np.exp(-0.5 * (dt / (10. if quality_version==2 else 12.))**2) + .015 * np.exp(-dt / 45.)
        w = quality * timeweight[:, None, None]
        z = np.einsum('thw,tchw->chw', w, x, optimize=False) / np.maximum(w.sum(0), 1e-8)
        red, green, nir, re, swir = z[2], z[1], z[6], z[4], z[8]
        vi = np.stack([(nir-red)/(nir+red+200), (nir-swir)/(nir+swir+200),
                       (nir-re)/(nir+re+200), (green-swir)/(green+swir+200)])
        out.append(np.concatenate([(z - MEAN[:, None, None]) / SCALE[:, None, None], vi*2-0.4]))
    return np.nan_to_num(np.stack(out).reshape(N_CHANNELS, *x.shape[-2:]), nan=0., posinf=5., neginf=-5.).clip(-5, 6).astype(np.float16)

def _prepare(task):
    ident, record, inputs, output, quality_version = task
    p = Path(output) / f'{ident}.npy'
    if not p.exists():
        x = np.load(Path(inputs) / f'S2_{ident}.npy')
        feat = make_features(x, record['dates'],quality_version)
        np.save(p, feat)
    return ident

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', default='/app/data/train/inputs')
    ap.add_argument('--output', default='/app/cache/features')
    ap.add_argument('--labels-only', action='store_true')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--quality-version',type=int,default=1)
    args = ap.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    meta = json.load(open(Path(args.inputs)/'metadata.json'))
    if args.labels_only:
        ids = {p.stem for p in Path('/app/data/train/labels').glob('*.png')}
        meta = {k:v for k,v in meta.items() if k in ids}
    tasks = [(k,v,args.inputs,args.output,args.quality_version) for k,v in meta.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(_prepare, tasks), 1):
            if i%50==0 or i==len(tasks): print(f'features {i}/{len(tasks)}', flush=True)

if __name__ == '__main__': main()
