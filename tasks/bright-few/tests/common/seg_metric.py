"""BRIGHT scoring, shared byte-for-byte by the validation self-check and the final grader.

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

# BRIGHT label ids. Every pixel is labelled and every class is scored, background included:
# there is no ignore value.
CLASS_NAMES = {0: "background", 1: "intact", 2: "damaged", 3: "destroyed"}
NUM_CLASSES = 4
LABEL_SUFFIXES = (".tif", ".png")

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


def read_label(path: str) -> np.ndarray:
    """A label file (trusted): single-band uint8 GeoTIFF or PNG, values 0..3."""
    with Image.open(path) as im:
        return np.array(im, dtype=np.uint8)


def new_confusion() -> np.ndarray:
    """Rows: true class 0..3. Columns: predicted class 0..3, then one for any other value."""
    return np.zeros((NUM_CLASSES, NUM_CLASSES + 1), dtype=np.int64)


def accumulate(conf: np.ndarray, gt: np.ndarray, pred: np.ndarray | None) -> None:
    """Add one pair. `pred=None` (missing or rejected mask) counts every pixel as wrong."""
    valid = gt < NUM_CLASSES
    g = gt[valid].astype(np.int64)
    if pred is None:
        p = np.full(g.shape, NUM_CLASSES, dtype=np.int64)
    else:
        p = pred[valid].astype(np.int64)
        p[p >= NUM_CLASSES] = NUM_CLASSES
    width = NUM_CLASSES + 1
    conf += np.bincount(g * width + p, minlength=NUM_CLASSES * width).reshape(NUM_CLASSES, width)


def _f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0


def diagnostics(conf: np.ndarray) -> dict:
    """The damage-assessment F1 scores BRIGHT's paper also reports (xView2 convention), for
    diagnosis only: they do not enter the reward.

    f1_loc: building (classes 1-3) vs background over all pixels. f1_damage_<class>: per damage
    class over the pixels whose true class is a building. f1_clf: harmonic mean of those three.
    f1_overall = 0.3 f1_loc + 0.7 f1_clf. overall_accuracy: share of pixels predicted right.
    """
    c = conf.astype(np.float64)
    tp_loc = c[1:, 1:NUM_CLASSES].sum()
    fp_loc = c[0, 1:NUM_CLASSES].sum()
    fn_loc = c[1:, 0].sum() + c[1:, NUM_CLASSES].sum()
    f1_loc = _f1(tp_loc, fp_loc, fn_loc)
    damage = {}
    for k in range(1, NUM_CLASSES):
        tp = c[k, k]
        fn = c[k].sum() - tp
        fp = sum(c[r, k] for r in range(1, NUM_CLASSES) if r != k)
        damage[CLASS_NAMES[k]] = _f1(tp, fp, fn)
    f1s = list(damage.values())
    f1_clf = len(f1s) / sum(1.0 / f for f in f1s) if all(f > 0 for f in f1s) else 0.0
    return {
        "f1_loc": float(f1_loc),
        "f1_clf": float(f1_clf),
        "f1_overall": float(0.3 * f1_loc + 0.7 * f1_clf),
        "f1_damage": {k: float(v) for k, v in damage.items()},
        "overall_accuracy": float(np.trace(c[:, :NUM_CLASSES]) / max(c.sum(), 1.0)),
    }


def summarize(conf: np.ndarray) -> dict:
    """Dataset-level IoU per class from the accumulated confusion matrix, and their mean."""
    tp = np.diag(conf[:, :NUM_CLASSES]).astype(np.float64)
    gt_px = conf.sum(axis=1).astype(np.float64)
    pred_px = conf[:, :NUM_CLASSES].sum(axis=0).astype(np.float64)
    union = gt_px + pred_px - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1.0), 0.0)
    # A class with no labelled pixel has no IoU; the build asserts every split has all four.
    present = gt_px > 0
    miou = float(iou[present].mean()) if present.any() else 0.0
    return {
        "miou": miou,
        "per_class_iou": {CLASS_NAMES[k]: (float(iou[k]) if present[k] else None)
                          for k in range(NUM_CLASSES)},
        "diagnostics": diagnostics(conf),
    }


def score_masks(gt_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <name>.png in the opened prediction directory against every label <name>.tif
    (or <name>.png) in gt_dir.

    `pred_dir_fd=None` means there is no usable prediction directory: every mask is missing.
    Returns (summary, problems); each problem names one mask that was scored as all wrong.
    """
    labels = sorted(n for n in os.listdir(gt_dir) if n.endswith(LABEL_SUFFIXES))
    if not labels:
        raise RuntimeError(f"no labels in {gt_dir}")
    conf = new_confusion()
    problems: list[str] = []
    for label in labels:
        gt = read_label(os.path.join(gt_dir, label))
        name = os.path.splitext(label)[0] + ".png"
        try:
            if pred_dir_fd is None:
                raise MaskError("missing")
            pred = read_mask(pred_dir_fd, name, gt.shape)
        except MaskError as e:
            pred = None
            problems.append(f"{name}: {e}")
        accumulate(conf, gt, pred)
    summary = summarize(conf)
    summary["n_tiles"] = len(labels)
    summary["n_unscorable"] = len(problems)
    return summary, problems
