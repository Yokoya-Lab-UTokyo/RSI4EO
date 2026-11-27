"""Scoring for this task, shared byte-for-byte by the validation self-check, the final grader and the starter.

TEMPLATE: replace the example below with your task's metric. The three copies of this file
(environment/evaluator/common/, tests/common/, environment/methods/main/) must stay identical;
`python check_common.py` checks that.

The rest of the task calls only the names in this block, so keep them:

    METRIC_NAME          str, shown to the agent with every self-check score
    SCORE_RANGE          (lo, hi): the grader refuses a score outside it
    FAIL_SCORE           what a run that produces nothing scores (the reward on any failure)
    INPUT_SUBDIR         name of the inputs folder inside a set directory (next to "labels")
    check_heldout(set_dir) -> int
                         raise if the set is incomplete; return its number of items
    score(set_dir, pred_dir_fd) -> (summary, problems)
                         summary["score"] is the reward; summary also needs "n_items" and
                         "n_unscorable". pred_dir_fd is an open directory fd, or None when there
                         is no usable output (then every item counts as missing). Read predictions
                         only through safeio (never follow a link, never trust a size): this code
                         runs as root next to the hidden labels.

Optional names, used when present:

    BREAKDOWN_DECIMALS   decimals of the breakdown returned to the agent (default 3)
    NOT_SHOWN            keys of the summary the self-check keeps from the agent
    check_submission(submission_dir) -> str | None
                         a rule checked on the submitted files themselves; a message means the
                         pipeline is not run and the run keeps FAIL_SCORE
    clean_submission(submission_dir) -> list[str]
                         files removed from a submission before it runs

EXAMPLE: semantic segmentation of RGB tiles. A set directory holds `inputs/<id>.png` (8-bit RGB)
and `labels/<id>.png` (8-bit, one class id per pixel, IGNORE_LABEL = not scored). The pipeline
writes `<id>.png` (single-channel 8-bit, same size as the input) for every input. The score is
the mean IoU over the classes, accumulated over all pixels of the set.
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

CLASS_NAMES = {0: "background", 1: "building", 2: "water"}       # TEMPLATE: your classes
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_LABEL = 255
MAX_MASK_BYTES = 16 * 1024 * 1024


def _ids(set_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(set_dir, "labels")) if n.endswith(".png"))


def check_heldout(set_dir: str) -> int:
    """The sealed set must be complete: one input for every label. Returns the item count."""
    ids = set(_ids(set_dir))
    inputs = {n[:-4] for n in os.listdir(os.path.join(set_dir, INPUT_SUBDIR)) if n.endswith(".png")}
    if not ids or ids != inputs:
        raise RuntimeError(f"held-out inputs and labels do not match: {len(inputs)} inputs, {len(ids)} labels")
    return len(ids)


def read_mask(dir_fd: int, name: str, shape: tuple[int, int]) -> np.ndarray:
    """One predicted mask: a single-channel 8-bit PNG of the label's size."""
    data = safeio.read_capped(dir_fd, name, MAX_MASK_BYTES)
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as im:
            if im.size != (shape[1], shape[0]):
                raise safeio.PredError(f"is {im.size[1]}x{im.size[0]} (HxW), expected {shape[0]}x{shape[1]}")
            if im.mode not in ("L", "P"):
                raise safeio.PredError(f"mode {im.mode!r} is not single-channel 8-bit")
            arr = np.array(im, dtype=np.uint8)
    except safeio.PredError:
        raise
    except Exception as e:
        raise safeio.PredError(f"not a readable PNG ({type(e).__name__})") from e
    if arr.shape != shape:
        raise safeio.PredError("decoded to an unexpected shape")
    return arr


def accumulate(conf: np.ndarray, gt: np.ndarray, pred: np.ndarray | None) -> None:
    """Add one item. `pred=None` (missing or rejected mask) counts every labelled pixel as wrong."""
    valid = gt != IGNORE_LABEL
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
    present = gt_px > 0                             # classes absent from the set's labels are left out
    miou = float(iou[present].mean()) if present.any() else 0.0
    return {"score": miou, "miou": miou,
            "overall_accuracy": float(tp.sum() / max(gt_px.sum(), 1.0)),
            "per_class_iou": {CLASS_NAMES[c]: (float(iou[c]) if present[c] else None) for c in range(NUM_CLASSES)}}


def score(set_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>.png in the opened prediction directory against every label of the set.

    `pred_dir_fd=None` means there is no usable prediction directory: every mask is missing.
    Returns (summary, problems); each problem names one mask that was scored as all wrong.
    """
    labels = os.path.join(set_dir, "labels")
    ids = _ids(set_dir)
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
            pred = read_mask(pred_dir_fd, f"{i}.png", gt.shape)
        except safeio.PredError as e:
            pred = None
            problems.append(f"{i}.png: {e}")
        accumulate(conf, gt, pred)
    summary = summarize(conf)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
