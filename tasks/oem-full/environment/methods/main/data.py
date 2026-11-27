"""Tile reading and the training crop sampler for the starter."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IGNORE_INDEX = 255          # label 0 (unlabelled) in the source data
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_image(path) -> np.ndarray:
    """H x W x 3 uint8."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 H x W x 3 -> normalised float 3 x H x W."""
    x = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TrainCrops(Dataset):
    """Random flipped/rotated crops from the labelled tiles. Targets are 0..7, 255 = ignore."""

    def __init__(self, root, crop: int, length: int, seed: int = 0):
        root = Path(root)
        self.crop, self.length, self.seed = crop, length, seed
        self.tiles = []
        for image_path in list_images(root / "images"):
            with Image.open(root / "labels" / f"{image_path.stem}.png") as im:
                label = np.array(im, dtype=np.uint8)
            self.tiles.append((read_image(image_path), label))
        if not self.tiles:
            raise RuntimeError(f"no labelled tiles under {root}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng((self.seed, index))     # each sample is a function of the seed
        image, label = self.tiles[rng.integers(len(self.tiles))]
        h, w = label.shape
        ch, cw = min(self.crop, h), min(self.crop, w)
        top, left = rng.integers(h - ch + 1), rng.integers(w - cw + 1)
        image = image[top:top + ch, left:left + cw]
        label = label[top:top + ch, left:left + cw]
        k = int(rng.integers(4))
        image, label = np.rot90(image, k), np.rot90(label, k)
        if rng.random() < 0.5:
            image, label = image[:, ::-1], label[:, ::-1]
        # A tile smaller than the crop is padded up to it, so every sample has the same
        # shape; the padding is label 0, which the loss ignores.
        pad_h, pad_w = self.crop - label.shape[0], self.crop - label.shape[1]
        if pad_h or pad_w:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)))
            label = np.pad(label, ((0, pad_h), (0, pad_w)))
        target = label.astype(np.int64) - 1          # classes 1..8 -> 0..7
        target[label == 0] = IGNORE_INDEX
        return to_tensor(image), torch.from_numpy(np.ascontiguousarray(target))
