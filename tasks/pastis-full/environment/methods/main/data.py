"""Reading PASTIS patches and the training sampler for the starter."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Per-band mean and standard deviation of the Sentinel-2 values (the dataset's own
# normalisation statistics for its first fold, rounded).
MEAN = np.array([1166, 1376, 1429, 1765, 2719, 3064, 3206, 3319, 2423, 1639], dtype=np.float32)
STD = np.array([1943, 1882, 1959, 1867, 1755, 1769, 1785, 1768, 1459, 1299], dtype=np.float32)
IGNORE_INDEX = 255          # the void label (19)
VOID_LABEL = 19


def list_ids(inputs) -> list[str]:
    return sorted(p.name[3:-4] for p in Path(inputs).glob("S2_*.npy"))


def read_series(inputs, patch_id: str) -> np.ndarray:
    """T x 10 x 128 x 128 float32, normalised per band."""
    x = np.load(Path(inputs) / f"S2_{patch_id}.npy").astype(np.float32)
    return (x - MEAN[None, :, None, None]) / STD[None, :, None, None]


def pick_dates(n_dates: int, k: int, rng=None) -> np.ndarray:
    """k date indices in time order: random when a generator is given, evenly spaced otherwise."""
    if n_dates <= k:
        return np.arange(n_dates)
    if rng is None:
        return np.linspace(0, n_dates - 1, k).round().astype(int)
    return np.sort(rng.choice(n_dates, size=k, replace=False))


class TrainPatches(Dataset):
    """Random flipped/rotated labelled patches with a random subset of their dates."""

    def __init__(self, root, dates: int, length: int, seed: int = 0):
        root = Path(root)
        self.inputs, self.dates, self.length, self.seed = root / "inputs", dates, length, seed
        self.ids = sorted(p.stem for p in (root / "labels").glob("*.png"))
        if not self.ids:
            raise RuntimeError(f"no labelled patches under {root}")
        self.labels = {i: np.array(Image.open(root / "labels" / f"{i}.png"), dtype=np.uint8) for i in self.ids}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng((self.seed, index))     # each sample is a function of the seed
        patch_id = self.ids[rng.integers(len(self.ids))]
        x = read_series(self.inputs, patch_id)
        idx = pick_dates(len(x), self.dates, rng)
        if len(idx) < self.dates:                           # short series: repeat dates to a fixed length
            idx = np.sort(np.concatenate([idx, rng.choice(idx, self.dates - len(idx))]))
        x, y = x[idx], self.labels[patch_id]
        k = int(rng.integers(4))
        x, y = np.rot90(x, k, axes=(2, 3)), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[..., ::-1], y[:, ::-1]
        target = y.astype(np.int64)
        target[y == VOID_LABEL] = IGNORE_INDEX
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(target))
