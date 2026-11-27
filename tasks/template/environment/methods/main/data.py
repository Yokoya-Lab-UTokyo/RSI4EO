"""Reading the example tiles and the training sampler for the starter.

TEMPLATE: this file, model.py, train.py and predict.py are the example task's starter. Replace
them with a plain, honest baseline for your task: it is what the agents start from, and its score
(`harbor run -a oracle`) is the reference every run is compared against.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet statistics: the starter's encoder was pretrained with them.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IGNORE_INDEX = 255


def list_ids(inputs) -> list[str]:
    return sorted(p.stem for p in Path(inputs).glob("*.png"))


def read_image(inputs, tile_id: str) -> np.ndarray:
    """3 x H x W float32, normalised."""
    x = np.asarray(Image.open(Path(inputs) / f"{tile_id}.png").convert("RGB"), dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1).copy()


class TrainTiles(Dataset):
    """Random crops of the labelled tiles, with flips."""

    def __init__(self, root, crop: int, length: int, seed: int = 0):
        root = Path(root)
        ids = sorted(p.stem for p in (root / "labels").glob("*.png"))
        if not ids:
            raise SystemExit(f"no labels under {root / 'labels'}")
        self.images = [read_image(root / "inputs", i) for i in ids]
        self.labels = [np.asarray(Image.open(root / "labels" / f"{i}.png"), dtype=np.int64) for i in ids]
        self.crop, self.length, self.seed = crop, length, seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, k: int):
        rng = np.random.default_rng((self.seed, k))
        j = int(rng.integers(len(self.images)))
        x, y = self.images[j], self.labels[j]
        h, w = y.shape
        c = min(self.crop, h, w)
        r0, c0 = int(rng.integers(h - c + 1)), int(rng.integers(w - c + 1))
        x, y = x[:, r0:r0 + c, c0:c0 + c], y[r0:r0 + c, c0:c0 + c]
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
