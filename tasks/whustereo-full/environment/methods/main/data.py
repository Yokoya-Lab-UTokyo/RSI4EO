"""Reading WHU-Stereo pairs: a set directory holds inputs/left/<id>.tif, inputs/right/<id>.tif and,
for sets with ground truth, labels/<id>.tif."""

import os

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from task_metric import MAX_DISP, MIN_DISP


def list_ids(set_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(set_dir, "inputs", "left")) if n.endswith(".tif"))


def read_image(path: str) -> np.ndarray:
    """A 16-bit panchromatic image, standardised per image as in the WHU-Stereo reference code."""
    x = tifffile.imread(path).astype(np.float32)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def read_pair(set_dir: str, pair_id: str) -> tuple[np.ndarray, np.ndarray]:
    return (read_image(os.path.join(set_dir, "inputs", "left", f"{pair_id}.tif")),
            read_image(os.path.join(set_dir, "inputs", "right", f"{pair_id}.tif")))


class LabelledPairs(Dataset):
    """Left, right and disparity of every labelled pair; pixels outside [MIN_DISP, MAX_DISP) are marked NaN."""

    def __init__(self, set_dir: str, ids: list[str] | None = None):
        self.set_dir = set_dir
        self.ids = ids if ids is not None else list_ids(set_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        left, right = read_pair(self.set_dir, self.ids[i])
        disp = tifffile.imread(os.path.join(self.set_dir, "labels", f"{self.ids[i]}.tif")).astype(np.float32)
        disp[~((disp >= MIN_DISP) & (disp < MAX_DISP))] = np.nan
        return torch.from_numpy(left)[None], torch.from_numpy(right)[None], torch.from_numpy(disp)[None]
