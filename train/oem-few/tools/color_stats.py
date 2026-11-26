"""Per-tile colour mean and standard deviation of the unlabelled pool (128-pixel thumbnails).

Usage: color_stats.py <output .npy>
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ps = sorted(Path('/app/data/unlabeled/images').glob('*.tif'))


def stats(p):
    with Image.open(p) as im:
        im = im.convert('RGB'); im.thumbnail((128, 128)); x = np.asarray(im, dtype=np.float32) / 255.
        valid = x.sum(2) > .03
        if valid.any():
            return np.stack((x[valid].mean(0), x[valid].std(0)))
        return np.array([[.4, .4, .4], [.2, .2, .2]], dtype=np.float32)


with ThreadPoolExecutor(16) as ex:
    out = list(ex.map(stats, ps))
np.save(sys.argv[1], np.array(out, dtype=np.float32))
print('Saved unlabelled color statistics:', len(out))
