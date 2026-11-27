"""SEVIR nowcasting scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Precipitation nowcasting on NEXRAD VIL: for every sample, 12 future frames (5 to 60 minutes
ahead, 384 x 384, VIL levels 0-255) are predicted from the 13 frames before. The score is
CSI-M, Earthformer's SEVIRSkillScore with metrics_mode "0": for each of the thresholds
16, 74, 133, 160, 181 and 219, hits (prediction >= threshold and truth >= threshold), misses and
false alarms are added up over all pixels, lead times and samples of the set; CSI = hits /
(hits + misses + false alarms); CSI-M is the mean over the six thresholds.

Also reported: CSI per threshold and per lead time, CSI-M after 4 x 4 and 16 x 16 max-pooling
(kernel = stride), HSS per threshold and its mean (Earthformer's formula) and the MSE on VIL / 255.
"""

from __future__ import annotations

import io
import os

import numpy as np

import safeio

METRIC_NAME = "CSI-M"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0
INPUT_SUBDIR = "inputs"

THRESHOLDS = (16, 74, 133, 160, 181, 219)
N_IN, N_OUT, SIZE = 13, 12, 384
POOLS = (4, 16)
PRED_DTYPES = (np.uint8, np.float16, np.float32)
MAX_PRED_BYTES = N_OUT * SIZE * SIZE * 4 + 4096
NOT_SHOWN = ()

# level[v] = number of thresholds that v reaches (0..6); a pixel is "at or above threshold k"
# when its level is > k.
_LUT = np.zeros(256, dtype=np.int64)
for _t in THRESHOLDS:
    _LUT[_t:] += 1
_NL = len(THRESHOLDS) + 1


def _ids(heldout_dir: str) -> list[str]:
    return sorted(n[:-4] for n in os.listdir(os.path.join(heldout_dir, "labels")) if n.endswith(".npy"))


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: one input sequence for every label. Returns the sample count."""
    ids = set(_ids(heldout_dir))
    inputs = {n[:-4] for n in os.listdir(os.path.join(heldout_dir, INPUT_SUBDIR)) if n.endswith(".npy")}
    if not ids or ids != inputs:
        raise RuntimeError(f"held-out inputs and labels do not match: {len(inputs)} inputs, {len(ids)} labels")
    return len(ids)


def read_prediction(dir_fd: int, name: str) -> np.ndarray:
    """One forecast: a .npy array of shape (12, 384, 384), uint8, float16 or float32, VIL levels 0-255.

    Float values are clipped to [0, 255] and compared with the thresholds as they are (15.9
    does not reach 16); NaN is an error.
    """
    data = safeio.read_capped(dir_fd, name, MAX_PRED_BYTES)
    try:
        arr = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as e:
        raise safeio.PredError(f"not a readable .npy file ({type(e).__name__})") from e
    if arr.shape != (N_OUT, SIZE, SIZE):
        raise safeio.PredError(f"has shape {arr.shape}, expected {(N_OUT, SIZE, SIZE)}")
    if arr.dtype not in PRED_DTYPES:
        raise safeio.PredError(f"has dtype {arr.dtype}, expected uint8, float16 or float32")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if not np.isfinite(arr).all():
            raise safeio.PredError("contains NaN or infinite values")
        arr = np.clip(arr, 0.0, 255.0)
    return arr


def _levels(a: np.ndarray) -> np.ndarray:
    """How many thresholds each value reaches (value >= threshold), as in Earthformer."""
    if a.dtype == np.uint8:
        return _LUT[a]
    return np.searchsorted(np.asarray(THRESHOLDS, dtype=np.float32), a, side="right").astype(np.int64)


def _pool(a: np.ndarray, k: int) -> np.ndarray:
    t, h, w = a.shape
    return a.reshape(t, h // k, k, w // k, k).max(axis=(2, 4))


class Accumulator:
    """Contingency counts per lead time and threshold, at full resolution and pooled, plus squared error."""

    def __init__(self) -> None:
        self.full = np.zeros((N_OUT, _NL, _NL), dtype=np.int64)       # [lead, truth level, pred level]
        self.pooled = {k: np.zeros((_NL, _NL), dtype=np.int64) for k in POOLS}
        self.sq_err = 0.0
        self.n_px = 0

    def add(self, gt: np.ndarray, pred: np.ndarray | None) -> None:
        """One sample. `pred=None` (missing or rejected) is scored as a forecast of 0 everywhere."""
        if pred is None:
            pred = np.zeros_like(gt)
        lg, lp = _levels(gt), _levels(pred)
        lead = np.arange(N_OUT, dtype=np.int64)[:, None, None]
        idx = (lead * _NL + lg) * _NL + lp
        self.full += np.bincount(idx.ravel(), minlength=N_OUT * _NL * _NL).reshape(N_OUT, _NL, _NL)
        for k in POOLS:
            pg, pp = _pool(lg, k), _pool(lp, k)
            self.pooled[k] += np.bincount((pg * _NL + pp).ravel(), minlength=_NL * _NL).reshape(_NL, _NL)
        d = (pred.astype(np.float32) - gt.astype(np.float32)) / 255.0
        self.sq_err += float(np.square(d, dtype=np.float64).sum())
        self.n_px += gt.size


def _scores(conf: np.ndarray) -> tuple[list[float], list[float]]:
    """CSI and HSS for each threshold from a [truth level, pred level] table."""
    csi, hss = [], []
    for k in range(len(THRESHOLDS)):
        t, p = np.arange(_NL)[:, None] > k, np.arange(_NL)[None, :] > k
        hits = float(conf[t & p].sum())
        misses = float(conf[t & ~p].sum())
        fas = float(conf[~t & p].sum())
        cn = float(conf[~t & ~p].sum())
        den = hits + misses + fas
        csi.append(hits / den if den > 0 else 0.0)
        hden = (hits + misses) * (misses + cn) + (hits + fas) * (fas + cn)
        hss.append(2.0 * (hits * cn - misses * fas) / hden if hden > 0 else 0.0)
    return csi, hss


def summarize(acc: Accumulator) -> dict:
    total = acc.full.sum(axis=0)
    csi, hss = _scores(total)
    csi_m = float(np.mean(csi))
    out = {"score": csi_m, "csi_m": csi_m,
           "csi": {str(t): c for t, c in zip(THRESHOLDS, csi)},
           "hss_m": float(np.mean(hss)),
           "hss": {str(t): h for t, h in zip(THRESHOLDS, hss)},
           "mse": acc.sq_err / max(acc.n_px, 1)}
    for k in POOLS:
        out[f"csi_m_pool{k}"] = float(np.mean(_scores(acc.pooled[k])[0]))
    out["csi_m_by_lead_minutes"] = {str(5 * (i + 1)): float(np.mean(_scores(acc.full[i])[0])) for i in range(N_OUT)}
    out["csi_by_lead_minutes"] = {str(5 * (i + 1)): {str(t): c for t, c in zip(THRESHOLDS, _scores(acc.full[i])[0])}
                                  for i in range(N_OUT)}
    return out


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>.npy in the opened prediction directory against every label of the set.

    `pred_dir_fd=None` means there is no usable prediction directory: every forecast is missing.
    Returns (summary, problems); each problem names one forecast that was scored as zero everywhere.
    """
    labels = os.path.join(heldout_dir, "labels")
    ids = _ids(heldout_dir)
    if not ids:
        raise RuntimeError(f"no labels in {labels}")
    acc = Accumulator()
    problems: list[str] = []
    for i in ids:
        gt = np.load(os.path.join(labels, f"{i}.npy"), allow_pickle=False)
        try:
            if pred_dir_fd is None:
                raise safeio.PredError("missing")
            pred = read_prediction(pred_dir_fd, f"{i}.npy")
        except safeio.PredError as e:
            pred = None
            problems.append(f"{i}.npy: {e}")
        acc.add(gt, pred)
    summary = summarize(acc)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
