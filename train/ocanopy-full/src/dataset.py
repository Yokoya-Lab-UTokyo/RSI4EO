"""Train-only sampling; TIFF reads preserve the near-infrared band without alpha conversion."""
import os
from pathlib import Path
import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)


def read_tif(path):
    x = tifffile.imread(path, maxworkers=1)
    if x.shape[0] == 4:
        x = x.transpose(1, 2, 0)
    return x


def make_split(root='/app/data/train', nval=768, seed=1729):
    ids = np.array(sorted(p.stem for p in (Path(root) / 'images').glob('*.tif')))
    order = np.random.default_rng(seed).permutation(len(ids))
    return ids[order[nval:]].tolist(), ids[order[:nval]].tolist()


class Crops(Dataset):
    def __init__(self, ids, crop=384, length=1000000, seed=1, root='/app/data/train', augment=True, scale=True):
        self.ids, self.crop, self.length, self.seed, self.root = ids, crop, length, seed, Path(root)
        self.augment, self.scale = augment, scale

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng((self.seed, index))
        tile = self.ids[rng.integers(len(self.ids))] if self.augment else self.ids[index % len(self.ids)]
        im = read_tif(self.root / 'images' / (tile + '.tif'))
        gt = cv2.imread(str(self.root / 'heights' / (tile + '.png')), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(self.root / 'masks' / (tile + '.png')), cv2.IMREAD_UNCHANGED)
        n = self.crop
        take = min(667, int(n * rng.uniform(.85, 1.2))) if self.augment and self.scale and rng.random() < .4 else n
        if take > im.shape[0]:
            extra = take-im.shape[0]
            # Native full tiles can be padded to a patch-aligned canvas. Random
            # translations vary patch phase; added pixels never enter the loss.
            if self.augment:
                before = 16+extra//2
                after = 16+extra-extra//2
            else:
                before, after = 0, extra
            im = cv2.copyMakeBorder(im,before,after,before,after,cv2.BORDER_REFLECT_101)
            gt = cv2.copyMakeBorder(gt,before,after,before,after,cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask,before,after,before,after,cv2.BORDER_CONSTANT,value=0)
        if self.augment:
            top, left = rng.integers(im.shape[0]+1-take, size=2)
        else:
            top = left = (im.shape[0]-take)//2
        im, gt, mask = (a[top:top+take, left:left+take] for a in (im, gt, mask))
        if take != n:
            im = cv2.resize(im, (n, n), interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt, (n, n), interpolation=cv2.INTER_NEAREST)
            mask = cv2.resize(mask, (n, n), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            k = int(rng.integers(4))
            im, gt, mask = (np.rot90(a, k) for a in (im, gt, mask))
            if rng.random() < .5:
                im, gt, mask = (a[:, ::-1] for a in (im, gt, mask))
        im = im.astype(np.float32) / 255.
        if self.augment and rng.random() < .8:
            gain = rng.uniform(.9, 1.1) * rng.uniform(.96, 1.04, size=(1, 1, 4))
            offset = rng.uniform(-.015, .015, size=(1, 1, 4))
            im = np.clip(im * gain + offset, 0, 1).astype(np.float32)
        return (torch.from_numpy(im.transpose(2, 0, 1).copy()),
                torch.from_numpy(gt.astype(np.float32).copy() / 10),
                torch.from_numpy((mask > 0).astype(np.float32).copy()))
