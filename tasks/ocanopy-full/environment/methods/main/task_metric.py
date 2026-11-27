"""Open-Canopy scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Canopy height regression from SPOT 6-7 images: one height map per 1 km tile, judged by the
mean absolute error (MAE) in metres over the scored pixels of the whole set. The scored pixels
are the dataset's own: inside the vegetation mask and with a true height below 60 m.
Predictions are clipped to 0-60 m, so the MAE lies in 0-60 m.

The score reported to Harbor is 1 - MAE / 8 m, not below 0, so that, as for every other task,
higher is better and a run that produces nothing scores 0. 8 m is the error of answering one
constant height everywhere (7.9 m on the test set for the best constant), so the score reads as
the share of that error a model removes: about 0.5 for the starter (MAE 4 m), about 0.69 for the
2.5 m the dataset's paper reports. Dividing by the 60 m range instead would squeeze every working
model into 0.93-0.96. The MAE itself is `mae_m` in the summary.
"""

from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image

import safeio

# The self-check shows the breakdown to this many decimals (1 cm of MAE: finer than the score's 4
# decimals would be a way around its rounding) and not the exact number of scored pixels.
BREAKDOWN_DECIMALS = 2
NOT_SHOWN = ("n_scored_pixels",)
METRIC_NAME = "1 - MAE / 8 m, not below 0 (higher is better; mae_m is the MAE in metres)"
REFERENCE_MAE_M = 8.0                   # the MAE of one constant height everywhere, rounded
MAX_HEIGHT_M = 60.0
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0                        # what a run that produces nothing scores
INPUT_SUBDIR = "inputs"
SHAPE = (667, 667)
MAX_FILE_BYTES = 8 * 1024 * 1024
TREE_COVER_M = 2.0
HEIGHT_BINS_M = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, MAX_HEIGHT_M)     # by true height, for the breakdown


def _ids(heldout_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(heldout_dir, "labels", "heights")) if n.endswith(".png"))


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: an image, a height map and a mask for every tile."""
    ids = set(_ids(heldout_dir))
    images = {n[:-4] for n in os.listdir(os.path.join(heldout_dir, INPUT_SUBDIR)) if n.endswith(".tif")}
    masks = {n[:-4] for n in os.listdir(os.path.join(heldout_dir, "labels", "masks")) if n.endswith(".png")}
    if not ids or ids != images or ids != masks:
        raise RuntimeError(f"held-out set is inconsistent: {len(images)} images, {len(ids)} height maps, {len(masks)} masks")
    return len(ids)


def read_height_png(data: bytes) -> np.ndarray:
    """A single-channel 16-bit PNG of 667 x 667 pixels holding heights in decimetres."""
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as im:
            if im.size != (SHAPE[1], SHAPE[0]):
                raise safeio.PredError(f"is {im.size[1]}x{im.size[0]} (HxW), expected {SHAPE[0]}x{SHAPE[1]}")
            if im.mode not in ("I;16", "I;16B", "I", "L"):
                raise safeio.PredError(f"mode {im.mode!r} is not single-channel 16-bit (or 8-bit)")
            arr = np.array(im)
    except safeio.PredError:
        raise
    except Exception as e:
        raise safeio.PredError(f"not a readable PNG ({type(e).__name__})") from e
    if arr.shape != SHAPE:
        raise safeio.PredError("decoded to an unexpected shape")
    return arr.astype(np.float32) / 10.0


def new_totals() -> dict:
    k = len(HEIGHT_BINS_M) - 1
    return {"n": 0, "abs": 0.0, "sq": 0.0, "err": 0.0, "nabs": 0.0, "inter": 0, "union": 0,
            "bin_n": [0] * k, "bin_abs": [0.0] * k}


def accumulate(tot: dict, gt_m: np.ndarray, mask: np.ndarray, pred_m: np.ndarray | None) -> None:
    """Add one tile. `pred_m=None` (missing or rejected file) gives every scored pixel the largest error."""
    g = gt_m[mask].astype(np.float64)
    if g.size == 0:
        return
    which = np.clip(np.digitize(g, HEIGHT_BINS_M[1:-1]), 0, len(HEIGHT_BINS_M) - 2)
    abs_err = np.full(g.size, MAX_HEIGHT_M) if pred_m is None else np.abs(np.clip(pred_m[mask].astype(np.float64), 0.0, MAX_HEIGHT_M) - g)
    for b in range(len(HEIGHT_BINS_M) - 1):
        sel = which == b
        tot["bin_n"][b] += int(sel.sum())
        tot["bin_abs"][b] += float(abs_err[sel].sum())
    if pred_m is None:
        tot["n"] += g.size
        tot["abs"] += MAX_HEIGHT_M * g.size
        tot["sq"] += MAX_HEIGHT_M ** 2 * g.size
        tot["err"] += MAX_HEIGHT_M * g.size
        tot["nabs"] += float((MAX_HEIGHT_M / (1.0 + g)).sum())
        tot["union"] += int((g >= TREE_COVER_M).sum())
        return
    p = np.clip(pred_m[mask].astype(np.float64), 0.0, MAX_HEIGHT_M)
    e = p - g
    tot["n"] += g.size
    tot["abs"] += float(np.abs(e).sum())
    tot["sq"] += float((e ** 2).sum())
    tot["err"] += float(e.sum())
    tot["nabs"] += float((np.abs(e) / (1.0 + g)).sum())
    tg, tp = g >= TREE_COVER_M, p >= TREE_COVER_M
    tot["inter"] += int((tg & tp).sum())
    tot["union"] += int((tg | tp).sum())


def summarize(tot: dict) -> dict:
    n = max(tot["n"], 1)
    mae = tot["abs"] / n
    return {"score": max(0.0, 1.0 - mae / REFERENCE_MAE_M), "mae_m": mae, "rmse_m": float(np.sqrt(tot["sq"] / n)), "bias_m": tot["err"] / n,
            "nmae": tot["nabs"] / n, "tree_cover_iou": tot["inter"] / max(tot["union"], 1), "n_scored_pixels": tot["n"],
            "mae_m_by_true_height": {f"{HEIGHT_BINS_M[b]:g}-{HEIGHT_BINS_M[b + 1]:g} m": (tot["bin_abs"][b] / tot["bin_n"][b] if tot["bin_n"][b] else None)
                                     for b in range(len(HEIGHT_BINS_M) - 1)}}


def read_truth(set_dir: str, tile_id: str) -> tuple[np.ndarray, np.ndarray]:
    """True heights in metres and the boolean mask of scored pixels of one tile."""
    with Image.open(os.path.join(set_dir, "labels", "heights", f"{tile_id}.png")) as im:
        gt = np.array(im).astype(np.float32) / 10.0
    with Image.open(os.path.join(set_dir, "labels", "masks", f"{tile_id}.png")) as im:
        mask = np.array(im) > 0
    return gt, mask


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>.png in the opened prediction directory against every tile of the set.

    `pred_dir_fd=None` means there is no usable prediction directory: every file is missing.
    Returns (summary, problems); each problem names one tile scored with the largest error.
    """
    ids = _ids(heldout_dir)
    if not ids:
        raise RuntimeError(f"no labels in {heldout_dir}")
    tot = new_totals()
    problems: list[str] = []
    for i in ids:
        gt, mask = read_truth(heldout_dir, i)
        try:
            if pred_dir_fd is None:
                raise safeio.PredError("missing")
            pred = read_height_png(safeio.read_capped(pred_dir_fd, f"{i}.png", MAX_FILE_BYTES))
        except safeio.PredError as e:
            pred = None
            problems.append(f"{i}.png: {e}")
        accumulate(tot, gt, mask, pred)
    summary = summarize(tot)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
