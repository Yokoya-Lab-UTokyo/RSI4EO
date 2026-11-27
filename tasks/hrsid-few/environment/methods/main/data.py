"""Image reading and the training dataset for the starter (COCO instance annotations)."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_image(path) -> np.ndarray:
    """H x W x 3 uint8 (the three channels of an HRSID image carry the same intensity)."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 H x W x 3 -> float 3 x H x W in [0, 1] (Mask R-CNN normalises it itself)."""
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255.0)


def instance_masks(ann: dict, height: int, width: int) -> np.ndarray:
    """The instance masks of a COCO annotation file's entries for one image, N x H x W uint8."""
    masks = []
    for a in ann:
        rles = mask_utils.frPyObjects(a["segmentation"], height, width)
        masks.append(mask_utils.decode(mask_utils.merge(rles)))
    return np.stack(masks) if masks else np.zeros((0, height, width), np.uint8)


class ShipDataset(Dataset):
    """Images and their ship masks, randomly flipped and rotated by multiples of 90 degrees."""

    def __init__(self, images_dir, annotations, seed: int = 0):
        self.images_dir = Path(images_dir)
        coco = json.loads(Path(annotations).read_text())
        by_image = {im["id"]: [] for im in coco["images"]}
        for a in coco["annotations"]:
            by_image[a["image_id"]].append(a)
        self.items = [(im, by_image[im["id"]]) for im in coco["images"]]
        self.seed = seed
        if not self.items:
            raise RuntimeError(f"no images in {annotations}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        im, anns = self.items[index]
        image = read_image(self.images_dir / im["file_name"])
        masks = instance_masks(anns, im["height"], im["width"])
        rng = np.random.default_rng((self.seed, index, torch.randint(1 << 30, ()).item()))
        k = int(rng.integers(4))
        image, masks = np.rot90(image, k), np.rot90(masks, k, axes=(1, 2))
        if rng.random() < 0.5:
            image, masks = image[:, ::-1], masks[:, :, ::-1]
        masks = np.ascontiguousarray(masks)
        # Boxes from the masks themselves, so they follow the flips; a mask that rasterised
        # to nothing (a sliver on the image border) is dropped.
        keep, boxes = [], []
        for i, m in enumerate(masks):
            ys, xs = np.nonzero(m)
            if len(xs):
                keep.append(i)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.ones(len(keep), dtype=torch.int64),
            "masks": torch.from_numpy(masks[keep]) if keep else torch.zeros((0, *masks.shape[1:]), dtype=torch.uint8),
        }
        return to_tensor(image), target


def collate(batch):
    return tuple(zip(*batch))
