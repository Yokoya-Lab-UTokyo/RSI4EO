"""Reading SEVIR VIL events and samples.

A training event is `<data>/events/<event>.npy`, uint8 of shape (49, 384, 384): 49 frames 5 minutes
apart. A sample is 25 consecutive frames of one event: 13 inputs followed by 12 targets.
"""

import csv
import os

import numpy as np
import torch
from torch.utils.data import Dataset

N_IN, N_OUT, FRAMES = 13, 12, 49


def list_events(data_dir: str) -> list[str]:
    """Event ids in time order (as in events.csv)."""
    with open(os.path.join(data_dir, "events.csv"), newline="") as f:
        return [r["event"] for r in csv.DictReader(f)]


def list_ids(input_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(input_dir) if n.endswith(".npy"))


class TrainSegments(Dataset):
    """Random 25-frame windows of the training events, as (inputs, targets) scaled to [0, 1]."""

    def __init__(self, data_dir: str, events: list[str], length: int, seed: int = 0):
        self.paths = [os.path.join(data_dir, "events", f"{e}.npy") for e in events]
        self.length = length
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, i))
        ev = np.load(self.paths[rng.integers(len(self.paths))], mmap_mode="r")
        start = int(rng.integers(FRAMES - N_IN - N_OUT + 1))
        seg = np.asarray(ev[start:start + N_IN + N_OUT], dtype=np.float32) / 255.0
        return torch.from_numpy(seg[:N_IN]), torch.from_numpy(seg[N_IN:])


class InputSamples(Dataset):
    """The 13-frame input sequences of a folder (`<id>.npy`, uint8 (13, 384, 384)), scaled to [0, 1]."""

    def __init__(self, input_dir: str):
        self.input_dir = input_dir
        self.ids = list_ids(input_dir)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        x = np.load(os.path.join(self.input_dir, f"{self.ids[i]}.npy")).astype(np.float32) / 255.0
        return self.ids[i], torch.from_numpy(x)
