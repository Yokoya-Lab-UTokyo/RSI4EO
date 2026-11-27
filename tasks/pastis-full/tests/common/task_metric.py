"""PASTIS scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Semantic segmentation of Sentinel-2 time series: one class-id mask per patch, scored by the
mean IoU over the 19 classes (background and 18 crop types) accumulated over all pixels of the
set. Pixels with the void label (19) are ignored.
"""

from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image

import safeio

METRIC_NAME = "mIoU"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0
INPUT_SUBDIR = "inputs"

CLASS_NAMES = {
    0: "background", 1: "meadow", 2: "soft_winter_wheat", 3: "corn", 4: "winter_barley",
    5: "winter_rapeseed", 6: "spring_barley", 7: "sunflower", 8: "grapevine", 9: "beet",
    10: "winter_triticale", 11: "winter_durum_wheat", 12: "fruits_vegetables_flowers",
    13: "potatoes", 14: "leguminous_fodder", 15: "soybeans", 16: "orchard", 17: "mixed_cereal",
    18: "sorghum"}
NUM_CLASSES = 19
VOID_LABEL = 19
SHAPE = (128, 128)
MAX_MASK_BYTES = 4 * 1024 * 1024


def _ids(heldout_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(heldout_dir, "labels")) if n.endswith(".png"))


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: one input series for every label. Returns the patch count."""
    ids = set(_ids(heldout_dir))
    inputs = {n[3:-4] for n in os.listdir(os.path.join(heldout_dir, INPUT_SUBDIR))
              if n.startswith("S2_") and n.endswith(".npy")}
    if not ids or ids != inputs:
        raise RuntimeError(f"held-out inputs and labels do not match: {len(inputs)} inputs, {len(ids)} labels")
    return len(ids)


def read_mask(dir_fd: int, name: str) -> np.ndarray:
    """One predicted mask: a single-channel 8-bit PNG of 128 x 128 pixels."""
    data = safeio.read_capped(dir_fd, name, MAX_MASK_BYTES)
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as im:
            if im.size != (SHAPE[1], SHAPE[0]):
                raise safeio.PredError(f"is {im.size[1]}x{im.size[0]} (HxW), expected {SHAPE[0]}x{SHAPE[1]}")
            if im.mode not in ("L", "P"):
                raise safeio.PredError(f"mode {im.mode!r} is not single-channel 8-bit")
            arr = np.array(im, dtype=np.uint8)
    except safeio.PredError:
        raise
    except Exception as e:
        raise safeio.PredError(f"not a readable PNG ({type(e).__name__})") from e
    if arr.shape != SHAPE:
        raise safeio.PredError("decoded to an unexpected shape")
    return arr


def accumulate(conf: np.ndarray, gt: np.ndarray, pred: np.ndarray | None) -> None:
    """Add one patch. `pred=None` (missing or rejected mask) counts every labelled pixel as wrong."""
    valid = gt < NUM_CLASSES
    g = gt[valid].astype(np.int64)
    if pred is None:
        p = np.full(g.shape, NUM_CLASSES, dtype=np.int64)
    else:
        p = pred[valid].astype(np.int64)
        p[p >= NUM_CLASSES] = NUM_CLASSES          # any other value is its own, always wrong, column
    width = NUM_CLASSES + 1
    conf += np.bincount(g * width + p, minlength=NUM_CLASSES * width).reshape(NUM_CLASSES, width)


def summarize(conf: np.ndarray) -> dict:
    tp = np.diag(conf[:, :NUM_CLASSES]).astype(np.float64)
    gt_px = conf.sum(axis=1).astype(np.float64)
    pred_px = conf[:, :NUM_CLASSES].sum(axis=0).astype(np.float64)
    union = gt_px + pred_px - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1.0), 0.0)
    present = gt_px > 0                             # the build asserts every split has all 19
    miou = float(iou[present].mean()) if present.any() else 0.0
    return {"score": miou, "miou": miou,
            "overall_accuracy": float(tp.sum() / max(gt_px.sum(), 1.0)),
            "per_class_iou": {CLASS_NAMES[c]: (float(iou[c]) if present[c] else None) for c in range(NUM_CLASSES)}}


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>.png in the opened prediction directory against every label of the set.

    `pred_dir_fd=None` means there is no usable prediction directory: every mask is missing.
    Returns (summary, problems); each problem names one mask that was scored as all wrong.
    """
    labels = os.path.join(heldout_dir, "labels")
    ids = _ids(heldout_dir)
    if not ids:
        raise RuntimeError(f"no labels in {labels}")
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES + 1), dtype=np.int64)
    problems: list[str] = []
    for i in ids:
        with Image.open(os.path.join(labels, f"{i}.png")) as im:
            gt = np.array(im, dtype=np.uint8)
        try:
            if pred_dir_fd is None:
                raise safeio.PredError("missing")
            pred = read_mask(pred_dir_fd, f"{i}.png")
        except safeio.PredError as e:
            pred = None
            problems.append(f"{i}.png: {e}")
        accumulate(conf, gt, pred)
    summary = summarize(conf)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
