"""Pair reading and the training crop sampler for the starter.

A pair is <root>/pre/<name>.tif (pre-event optical, RGB uint8) and <root>/post/<name>.tif
(post-event SAR amplitude, one band uint8), both 1024 x 1024 on the same grid; its label, when
there is one, is <root>/labels/<name>.tif (uint8: 0 background, 1 intact, 2 damaged, 3 destroyed).
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet statistics for the optical image; the SAR band is repeated into three channels and
# normalised the same way, so both encoders can start from the ImageNet weights.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_pairs(root) -> list[str]:
    """Names of the pairs under root (those that have both a pre and a post image)."""
    root = Path(root)
    pre = {p.stem for p in (root / "pre").glob("*.tif")}
    post = {p.stem for p in (root / "post").glob("*.tif")}
    return sorted(pre & post)


def read_array(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im)


def read_pair(root, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(optical H x W x 3 uint8, SAR H x W uint8)."""
    root = Path(root)
    opt = read_array(root / "pre" / f"{name}.tif")
    if opt.ndim == 2:
        opt = np.repeat(opt[..., None], 3, axis=2)
    sar = read_array(root / "post" / f"{name}.tif")
    if sar.ndim == 3:
        sar = sar[..., 0]
    return opt[..., :3], sar


def to_tensor(opt: np.ndarray, sar: np.ndarray) -> torch.Tensor:
    """uint8 optical H x W x 3 + SAR H x W -> normalised float 6 x H x W (optical, then SAR x 3)."""
    x = np.concatenate([opt, np.repeat(sar[..., None], 3, axis=2)], axis=2).astype(np.float32) / 255.0
    x = (x - np.tile(MEAN, 2)) / np.tile(STD, 2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TrainCrops(Dataset):
    """Random flipped/rotated crops from the labelled pairs. Targets are 0..3."""

    def __init__(self, root, crop: int, length: int, seed: int = 0):
        self.root = Path(root)
        self.crop, self.length, self.seed = crop, length, seed
        self.names = list_pairs(self.root)
        if not self.names:
            raise RuntimeError(f"no labelled pairs under {root}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng((self.seed, index))     # each sample is a function of the seed
        name = self.names[rng.integers(len(self.names))]
        opt, sar = read_pair(self.root, name)
        label = read_array(self.root / "labels" / f"{name}.tif").astype(np.uint8)
        h, w = label.shape
        ch, cw = min(self.crop, h), min(self.crop, w)
        top, left = rng.integers(h - ch + 1), rng.integers(w - cw + 1)
        sl = (slice(top, top + ch), slice(left, left + cw))
        opt, sar, label = opt[sl], sar[sl], label[sl]
        k = int(rng.integers(4))
        opt, sar, label = np.rot90(opt, k), np.rot90(sar, k), np.rot90(label, k)
        if rng.random() < 0.5:
            opt, sar, label = opt[:, ::-1], sar[:, ::-1], label[:, ::-1]
        return to_tensor(opt, sar), torch.from_numpy(np.ascontiguousarray(label).astype(np.int64))
