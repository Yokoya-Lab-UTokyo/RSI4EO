"""WHU-Stereo scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Stereo matching of GaoFen-7 epipolar pairs: one disparity map for the left image of every pair,
judged by D1, the share of scored pixels whose disparity error is more than 3 pixels, over all
scored pixels of the whole set pooled together (the dataset's `evaluate_all`, not a per-image
mean). Scored pixels are those whose true disparity is in [-128, 64), as in the dataset's
`evaluation.py`; everything else in a ground-truth map (no LiDAR return, -999) is not scored.
Predictions are matched to ground truth by file name.

The score reported to Harbor is 1 - D1, so that, as for every other task, higher is better and a
run that produces nothing scores 0. D1 itself is `d1` in the summary, next to the end-point
error (`epe`, mean absolute disparity error in pixels over the same pixels) and both per city.
"""

from __future__ import annotations

import io
import json
import os

import numpy as np
import tifffile

import safeio

METRIC_NAME = "1 - D1 (higher is better; d1 is the share of scored pixels with an error above 3 px)"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0                        # what a run that produces nothing scores
INPUT_SUBDIR = "inputs"
SHAPE = (1024, 1024)
MIN_DISP, MAX_DISP = -128.0, 64.0       # scored true disparities: MIN_DISP <= d < MAX_DISP
ERROR_PX = 3.0                          # D1 threshold
MISSING_ERROR_PX = MAX_DISP - MIN_DISP  # error given to every scored pixel of a missing or unusable map
MAX_FILE_BYTES = 16 * 1024 * 1024
NOT_SHOWN = ("n_scored_pixels",)


def _ids(heldout_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(heldout_dir, "labels")) if n.endswith(".tif"))


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: a left image, a right image and a disparity map for every pair."""
    ids = set(_ids(heldout_dir))
    inp = os.path.join(heldout_dir, INPUT_SUBDIR)
    left = {n[:-4] for n in os.listdir(os.path.join(inp, "left")) if n.endswith(".tif")}
    right = {n[:-4] for n in os.listdir(os.path.join(inp, "right")) if n.endswith(".tif")}
    if not ids or ids != left or ids != right:
        raise RuntimeError(f"held-out set is inconsistent: {len(left)} left, {len(right)} right, {len(ids)} disparity maps")
    return len(ids)


def read_disparity(data: bytes) -> np.ndarray:
    """A single-band floating-point (or integer) TIFF of 1024 x 1024 pixels holding disparities."""
    try:
        with tifffile.TiffFile(io.BytesIO(data)) as tif:
            if len(tif.pages) != 1:
                raise safeio.PredError(f"has {len(tif.pages)} pages, expected 1")
            page = tif.pages[0]
            if tuple(page.shape) != SHAPE:
                raise safeio.PredError(f"has shape {tuple(page.shape)}, expected {SHAPE} (one band)")
            if page.dtype is None or page.dtype.kind not in "fiu":
                raise safeio.PredError(f"data type {page.dtype} is not numeric")
            arr = page.asarray()
    except safeio.PredError:
        raise
    except Exception as e:
        raise safeio.PredError(f"not a readable TIFF ({type(e).__name__})") from e
    if arr.shape != SHAPE:
        raise safeio.PredError("decoded to an unexpected shape")
    return arr.astype(np.float64)


def read_truth(set_dir: str, pair_id: str) -> np.ndarray:
    return tifffile.imread(os.path.join(set_dir, "labels", f"{pair_id}.tif")).astype(np.float64)


def new_totals() -> dict:
    return {"n": 0, "bad": 0, "bad1": 0, "bad2": 0, "abs": 0.0}


def accumulate(tot: dict, gt: np.ndarray, pred: np.ndarray | None) -> None:
    """Add one pair. `pred=None` (missing or rejected map) makes every scored pixel wrong."""
    valid = np.isfinite(gt) & (gt >= MIN_DISP) & (gt < MAX_DISP)
    n = int(valid.sum())
    if n == 0:
        return
    if pred is None:
        err = np.full(n, MISSING_ERROR_PX)
    else:
        err = np.abs(pred[valid] - gt[valid])
        err[~np.isfinite(err)] = MISSING_ERROR_PX      # NaN or infinite predictions are wrong
    tot["n"] += n
    tot["bad"] += int((err > ERROR_PX).sum())
    tot["bad1"] += int((err > 1.0).sum())
    tot["bad2"] += int((err > 2.0).sum())
    tot["abs"] += float(err.sum())


def summarize(tot: dict, by_city: dict[str, dict] | None = None) -> dict:
    n = max(tot["n"], 1)
    d1 = tot["bad"] / n
    out = {"score": 1.0 - d1, "d1": d1, "epe": tot["abs"] / n,
           "bad_1px": tot["bad1"] / n, "bad_2px": tot["bad2"] / n, "n_scored_pixels": tot["n"]}
    if by_city:
        out["d1_by_city"] = {c: t["bad"] / max(t["n"], 1) for c, t in sorted(by_city.items())}
        out["epe_by_city"] = {c: t["abs"] / max(t["n"], 1) for c, t in sorted(by_city.items())}
    return out


def _cities(set_dir: str) -> dict[str, str]:
    path = os.path.join(set_dir, "labels", "cities.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>.tif in the opened prediction directory against every pair of the set.

    `pred_dir_fd=None` means there is no usable prediction directory: every map is missing.
    Returns (summary, problems); each problem names one pair whose map was scored as all wrong.
    """
    ids = _ids(heldout_dir)
    if not ids:
        raise RuntimeError(f"no labels in {heldout_dir}")
    cities = _cities(heldout_dir)
    tot = new_totals()
    by_city: dict[str, dict] = {}
    problems: list[str] = []
    for i in ids:
        gt = read_truth(heldout_dir, i)
        try:
            if pred_dir_fd is None:
                raise safeio.PredError("missing")
            pred = read_disparity(safeio.read_capped(pred_dir_fd, f"{i}.tif", MAX_FILE_BYTES))
        except safeio.PredError as e:
            pred = None
            problems.append(f"{i}.tif: {e}")
        accumulate(tot, gt, pred)
        if i in cities:
            accumulate(by_city.setdefault(cities[i], new_totals()), gt, pred)
    summary = summarize(tot, by_city)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
