"""Tile reading and the training crop sampler for the starter."""

from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import Dataset

# The same constant for every band, as in the dataset's own baselines.
MEAN, STD = 124.0, 124.0


def list_ids(folder) -> list[str]:
    return sorted(p.stem for p in Path(folder).glob("*.tif"))


def read_image(path) -> np.ndarray:
    """4 x H x W uint8: red, green, blue, near infrared."""
    with rasterio.open(path) as src:
        return src.read()


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((image.astype(np.float32) - MEAN) / STD)


class TrainCrops(Dataset):
    """Random flipped/rotated crops from the labelled tiles: image, height in metres, mask of scored pixels."""

    def __init__(self, root, crop: int, length: int, seed: int = 0):
        root = Path(root)
        self.root, self.crop, self.length, self.seed = root, crop, length, seed
        self.ids = sorted(p.stem for p in (root / "heights").glob("*.png"))
        if not self.ids:
            raise RuntimeError(f"no labelled tiles under {root}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng((self.seed, index))     # each sample is a function of the seed
        tile = self.ids[rng.integers(len(self.ids))]
        image = read_image(self.root / "images" / f"{tile}.tif")
        height = np.array(Image.open(self.root / "heights" / f"{tile}.png")).astype(np.float32) / 10.0
        mask = np.array(Image.open(self.root / "masks" / f"{tile}.png")) > 0
        h, w = height.shape
        top, left = rng.integers(h - self.crop + 1), rng.integers(w - self.crop + 1)
        sl = (slice(top, top + self.crop), slice(left, left + self.crop))
        image, height, mask = image[(slice(None), *sl)], height[sl], mask[sl]
        k = int(rng.integers(4))
        image, height, mask = np.rot90(image, k, axes=(1, 2)), np.rot90(height, k), np.rot90(mask, k)
        if rng.random() < 0.5:
            image, height, mask = image[..., ::-1], height[:, ::-1], mask[:, ::-1]
        return (to_tensor(np.ascontiguousarray(image)), torch.from_numpy(np.ascontiguousarray(height)),
                torch.from_numpy(np.ascontiguousarray(mask)))
