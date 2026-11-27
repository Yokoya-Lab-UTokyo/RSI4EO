"""OpenEarthMap scoring, shared byte-for-byte by the validation self-check and the final grader.

Both sides must report the same number for the same masks, so this file exists as identical
copies: in the self-check sidecar, in the grader, and next to the starter's evaluate.py. The
task authors' sync check keeps them equal.

Every prediction file is untrusted input read by a privileged process that sits next to
the hidden labels, so nothing here follows a symlink, blocks on a pipe, or trusts a size.
"""

from __future__ import annotations

import io
import os
import stat

import numpy as np
from PIL import Image

# OpenEarthMap label ids. 0 is "unlabelled" in the source data and is ignored when scoring.
CLASS_NAMES = {1: "bareland", 2: "rangeland", 3: "developed_space", 4: "road",
               5: "tree", 6: "water", 7: "agriculture_land", 8: "building"}
NUM_CLASSES = 8
IGNORE_LABEL = 0

MAX_MASK_BYTES = 32 * 1024 * 1024


class MaskError(ValueError):
    """A prediction that cannot be scored. The message is safe to show to its author."""


def open_dir_beneath(root: str, rel: str) -> int:
    """Open root/rel as a directory fd, refusing a symlink at every component below root.

    A prediction directory lives on storage its author controls, while the reader runs
    inside the container that holds the labels: a symlink anywhere on the path would
    otherwise resolve there and point the scorer at the labels themselves.
    """
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in rel.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                raise MaskError("path must not contain '..'")
            try:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                raise MaskError(f"cannot open {part!r} as a real directory ({e.strerror})") from e
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_mask(dir_fd: int, name: str, shape: tuple[int, int]) -> np.ndarray:
    """Read one predicted mask: a single-channel 8-bit PNG of exactly `shape` (H, W)."""
    try:
        # O_NONBLOCK so a planted FIFO returns at once instead of hanging the scorer.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        raise MaskError("missing") from None
    except OSError as e:
        raise MaskError(f"cannot be opened ({e.strerror})") from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MaskError("not a regular file")
        if st.st_size > MAX_MASK_BYTES:
            raise MaskError("file too large")
        # Size and read share one fd, and the read is capped: st_size need not be honest.
        chunks, total = [], 0
        while total <= MAX_MASK_BYTES:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > MAX_MASK_BYTES:
            raise MaskError("file too large")
    finally:
        os.close(fd)

    try:
        with Image.open(io.BytesIO(b"".join(chunks)), formats=("PNG",)) as im:
            # Checked from the header, before any pixel is decoded.
            if im.size != (shape[1], shape[0]):
                raise MaskError(f"is {im.size[1]}x{im.size[0]} (HxW), expected {shape[0]}x{shape[1]}")
            if im.mode not in ("L", "P"):
                raise MaskError(f"mode {im.mode!r} is not single-channel 8-bit")
            arr = np.array(im, dtype=np.uint8)
    except MaskError:
        raise
    except Exception as e:
        raise MaskError(f"not a readable PNG ({type(e).__name__})") from e
    if arr.shape != shape:
        raise MaskError("decoded to an unexpected shape")
    return arr


def new_confusion() -> np.ndarray:
    """Rows: true class 1..8. Columns: predicted class 1..8, then one for any other value."""
    return np.zeros((NUM_CLASSES, NUM_CLASSES + 1), dtype=np.int64)


def accumulate(conf: np.ndarray, gt: np.ndarray, pred: np.ndarray | None) -> None:
    """Add one tile. `pred=None` (missing or rejected mask) counts every labelled pixel as wrong."""
    valid = (gt >= 1) & (gt <= NUM_CLASSES)
    g = gt[valid].astype(np.int64) - 1
    if pred is None:
        p = np.full(g.shape, NUM_CLASSES, dtype=np.int64)
    else:
        p = pred[valid].astype(np.int64) - 1
        p[(p < 0) | (p >= NUM_CLASSES)] = NUM_CLASSES
    width = NUM_CLASSES + 1
    conf += np.bincount(g * width + p, minlength=NUM_CLASSES * width).reshape(NUM_CLASSES, width)


def summarize(conf: np.ndarray) -> dict:
    """Dataset-level IoU per class from the accumulated confusion matrix, and their mean."""
    tp = np.diag(conf[:, :NUM_CLASSES]).astype(np.float64)
    gt_px = conf.sum(axis=1).astype(np.float64)
    pred_px = conf[:, :NUM_CLASSES].sum(axis=0).astype(np.float64)
    union = gt_px + pred_px - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1.0), 0.0)
    # A class with no labelled pixel has no IoU; the build asserts every split has all eight.
    present = gt_px > 0
    miou = float(iou[present].mean()) if present.any() else 0.0
    return {
        "miou": miou,
        "per_class_iou": {CLASS_NAMES[c + 1]: (float(iou[c]) if present[c] else None)
                          for c in range(NUM_CLASSES)},
    }


def score_masks(gt_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <stem>.png in the opened prediction directory against every label in gt_dir.

    `pred_dir_fd=None` means there is no usable prediction directory: every mask is missing.
    Returns (summary, problems); each problem names one mask that was scored as all wrong.
    """
    names = sorted(n for n in os.listdir(gt_dir) if n.endswith(".png"))
    if not names:
        raise RuntimeError(f"no labels in {gt_dir}")
    conf = new_confusion()
    problems: list[str] = []
    for name in names:
        with Image.open(os.path.join(gt_dir, name)) as im:
            gt = np.array(im, dtype=np.uint8)
        try:
            if pred_dir_fd is None:
                raise MaskError("missing")
            pred = read_mask(pred_dir_fd, name, gt.shape)
        except MaskError as e:
            pred = None
            problems.append(f"{name}: {e}")
        accumulate(conf, gt, pred)
    summary = summarize(conf)
    summary["n_tiles"] = len(names)
    summary["n_unscorable"] = len(problems)
    return summary, problems
