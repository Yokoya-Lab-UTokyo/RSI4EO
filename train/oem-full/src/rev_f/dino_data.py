"""RGB/label loading, reproducible local split, and segmentation augmentation."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

cv2.setNumThreads(0)


def read_pair(path, root=None):
    image = np.array(Image.open(path).convert('RGB'))
    root = Path(root) if root else path.parent.parent
    label = np.array(Image.open(root / 'labels' / (path.stem + '.png')))
    return image, label


def get_split(root='/app/data/train'):
    files = sorted((Path(root) / 'images').glob('*.tif'))
    groups = defaultdict(list)
    for p in files:
        groups[p.stem.rsplit('_', 1)[0]].append(p)
    rng = np.random.default_rng(493)
    val = []
    for region, paths in sorted(groups.items()):
        n = 2 if len(paths) >= 20 else (1 if len(paths) >= 3 else 0)
        val.extend([paths[i] for i in rng.permutation(len(paths))[:n]])
    val_set = set(val)
    return [p for p in files if p not in val_set], sorted(val)


class CropDataset(Dataset):
    def __init__(self, paths, length, crop=512, seed=0, root=None,
                 scale_min=.6, scale_max=1.8, rare_prob=.25, augment=True, regions=None, rotate_prob=0., geography=None, whole_prob=0., color_strength=.2, native_scales=None, region_prob=0.):
        self.paths = paths
        self.length, self.crop, self.seed = length, crop, seed
        self.scale_min, self.scale_max = scale_min, scale_max
        self.rare_prob, self.augment = rare_prob, augment
        self.rotate_prob = rotate_prob
        self.whole_prob = whole_prob
        self.color_strength = color_strength
        self.native_scales = native_scales or {}
        self.region_prob = region_prob
        regional_tiles = defaultdict(list)
        for ti, path in enumerate(paths):
            regional_tiles[path.stem.rsplit('_', 1)[0]].append(ti)
        self.regional_tiles = list(regional_tiles.values())
        self.region_map = {name: i+1 for i, name in enumerate(regions or [])}
        self.geography = geography or {}
        self.geo_tiles = json.loads(Path('geo_tiles.json').read_text()) if self.geography else {}
        with ThreadPoolExecutor(8) as pool:
            self.tiles = list(pool.map(lambda p: read_pair(p, root), paths))
        self.class_tiles = [[] for _ in range(8)]
        self.locations = []
        for ti, (_, lab) in enumerate(self.tiles):
            small = lab[::8, ::8]
            locs = []
            for cl in range(1, 9):
                loc = np.argwhere(small == cl).astype(np.int16) * 8
                locs.append(loc)
                if len(loc) >= 4:
                    self.class_tiles[cl - 1].append(ti)
            self.locations.append(locs)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        targeted = rng.random() < self.rare_prob
        cl = int(rng.integers(8))
        if targeted and self.class_tiles[cl]:
            ti = int(rng.choice(self.class_tiles[cl]))
        else:
            if self.region_prob and rng.random() < self.region_prob:
                ti = int(rng.choice(self.regional_tiles[int(rng.integers(len(self.regional_tiles)))]))
            else:
                ti = int(rng.integers(len(self.tiles)))
            targeted = False
        image, label = self.tiles[ti]
        h, w = label.shape
        # Most crops retain the native pixel scale; the remainder cover a broad scale range.
        scale = 1.0 if rng.random() < .25 else float(np.exp(rng.uniform(np.log(self.scale_min), np.log(self.scale_max))))
        scale *= self.native_scales.get(self.paths[ti].stem, 1.)
        side = max(64, int(round(self.crop / scale)))
        if self.whole_prob and rng.random() < self.whole_prob:
            side = max(h, w)
            targeted = False
        ch, cw = min(side, h), min(side, w)
        if targeted:
            cy, cx = self.locations[ti][cl][rng.integers(len(self.locations[ti][cl]))]
            top = int(np.clip(cy - rng.uniform(.2, .8) * ch, 0, h - ch))
            left = int(np.clip(cx - rng.uniform(.2, .8) * cw, 0, w - cw))
        else:
            top, left = int(rng.integers(h - ch + 1)), int(rng.integers(w - cw + 1))
        if self.geography:
            from geo_context import geo_vector
            geo = geo_vector(self.geo_tiles.get(self.paths[ti].stem), self.geography,
                             self.paths[ti].stem.rsplit('_', 1)[0], left+cw/2, top+ch/2, self.crop/side)
        image = image[top:top+ch, left:left+cw].copy()
        label = label[top:top+ch, left:left+cw].copy()
        if ch != side or cw != side:
            image = cv2.copyMakeBorder(image, 0, side-ch, 0, side-cw, cv2.BORDER_REFLECT_101)
            label = cv2.copyMakeBorder(label, 0, side-ch, 0, side-cw, cv2.BORDER_CONSTANT, value=0)
        if side != self.crop:
            image = cv2.resize(image, (self.crop, self.crop), interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            k = int(rng.integers(4))
            image, label = np.rot90(image, k), np.rot90(label, k)
            if rng.random() < .5:
                image, label = image[:, ::-1], label[:, ::-1]
            image = np.ascontiguousarray(image)
            if rng.random() < self.rotate_prob:
                matrix = cv2.getRotationMatrix2D((self.crop/2, self.crop/2), float(rng.uniform(-45, 45)), 1.)
                image = cv2.warpAffine(image, matrix, (self.crop, self.crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                label = cv2.warpAffine(np.ascontiguousarray(label), matrix, (self.crop, self.crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if rng.random() < .75:
                x = image.astype(np.float32) / 255
                contrast, brightness, saturation = rng.uniform(1-self.color_strength, 1+self.color_strength, 3)
                gray = x.mean(2, keepdims=True)
                x = (gray + (x - gray) * saturation) * brightness
                x = (x - .45) * contrast + .45
                if rng.random() < .25:
                    x *= rng.uniform(.9, 1.1, (1, 1, 3)).astype(np.float32)
                image = (np.clip(x, 0, 1) * 255).astype(np.uint8)
            if rng.random() < .08:
                image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(.2, 1.2)))
            if rng.random() < .05:
                image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        target = label.astype(np.int64) - 1
        target[label == 0] = 255
        tensors = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), torch.from_numpy(np.ascontiguousarray(target))
        if self.region_map:
            if self.geography:
                return (*tensors, self.region_map.get(self.paths[ti].stem.rsplit('_', 1)[0], 0), torch.from_numpy(geo))
            return (*tensors, self.region_map.get(self.paths[ti].stem.rsplit('_', 1)[0], 0))
        return tensors


class ValidationCrops(Dataset):
    def __init__(self, paths, crop=512, root='/app/data/train', regions=None):
        self.paths, self.crop, self.root = paths, crop, root
        self.region_map = {name: i+1 for i, name in enumerate(regions or [])}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image, label = read_pair(self.paths[index], self.root)
        h, w = label.shape
        side = self.crop
        top, left = max(0, (h-side)//2), max(0, (w-side)//2)
        image, label = image[top:top+side, left:left+side], label[top:top+side, left:left+side]
        ph, pw = side-label.shape[0], side-label.shape[1]
        if ph or pw:
            image = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            label = cv2.copyMakeBorder(label, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        target = label.astype(np.int64)-1
        target[label == 0] = 255
        tensors = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), torch.from_numpy(target)
        if self.region_map:
            return (*tensors, self.region_map.get(self.paths[index].stem.rsplit('_', 1)[0], 0))
        return tensors


class ValidationTiles(Dataset):
    def __init__(self, paths, geography=None):
        self.paths = paths
        self.geography = geography

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image, label = read_pair(self.paths[index])
        target = label.astype(np.int64)-1
        target[label == 0] = 255
        result = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), torch.from_numpy(target), self.paths[index].stem.rsplit('_', 1)[0]
        if self.geography:
            return (*result, str(self.paths[index]))
        return result
