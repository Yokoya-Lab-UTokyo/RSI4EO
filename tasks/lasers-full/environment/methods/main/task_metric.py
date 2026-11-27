"""LaSeRS scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Reasoning segmentation with an ordered list of masks: a query asks for one or more target
categories, and the answer is one mask per category, in the order the query asks for them
(all instances of a category in one mask). This follows the official LaSeRS evaluation
(SegEarth-R2 `eval.py`):

- masks are compared on the 1024 x 1024 canvas: every mask, true or predicted, is resized
  bilinearly to 1024 x 1024 (align_corners=False) and every pixel above 0 is set;
- the k-th predicted mask is paired with the k-th true mask; a prediction with fewer masks is
  padded by repeating its last mask, one with more is cut; no mask at all is all background;
- the IoU of each pair (1 when both are empty) is averaged over the true masks of a subset,
  and the score is the unweighted mean over the subsets (the nine official subsets on the
  test set). The cIoU is, per subset, total intersection over total union, then the same mean.
"""

from __future__ import annotations

import io
import json
import os
import re

import numpy as np
from PIL import Image

import safeio

METRIC_NAME = "gIoU"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0
INPUT_SUBDIR = "inputs"
CANVAS = 1024
MAX_MASKS = 16                  # predicted masks read per query; more are ignored
MAX_MASK_BYTES = 16 * 1024 * 1024
_LABEL = re.compile(r"^(?P<id>[A-Za-z0-9]+)_(?P<k>[1-9][0-9]*)\.png$")


def mask_name(query_id: str, k: int) -> str:
    """File name of the k-th mask (k = 1, 2, ...) of a query."""
    return f"{query_id}_{k}.png"


def _resize_axis(a: np.ndarray, n_out: int, axis: int) -> np.ndarray:
    """Linear resize along one axis with align_corners=False, as torch.nn.functional.interpolate."""
    n_in = a.shape[axis]
    if n_in == n_out:
        return a
    scale = n_in / n_out
    src = (np.arange(n_out, dtype=np.float64) + 0.5) * scale - 0.5
    src = np.clip(src, 0.0, None)
    lo = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    hi = np.minimum(lo + 1, n_in - 1)
    w = (src - lo).astype(np.float32)
    a_lo = np.take(a, lo, axis=axis)
    a_hi = np.take(a, hi, axis=axis)
    shape = [1] * a.ndim
    shape[axis] = n_out
    w = w.reshape(shape)
    return a_lo * (1.0 - w) + a_hi * w


def to_canvas(mask: np.ndarray) -> np.ndarray:
    """A binary mask of any size -> the binary 1024 x 1024 mask the official evaluation compares."""
    a = mask.astype(np.float32)
    a = _resize_axis(a, CANVAS, 0)
    a = _resize_axis(a, CANVAS, 1)
    return a > 0


def read_mask(data: bytes, shape: tuple[int, int]) -> np.ndarray:
    """One predicted mask: a single-channel 8-bit PNG of the image's size; non-zero pixels are the target."""
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as im:
            if im.size != (shape[1], shape[0]):
                raise safeio.PredError(f"is {im.size[1]}x{im.size[0]} (HxW), expected {shape[0]}x{shape[1]}")
            if im.mode not in ("L", "P", "1"):
                raise safeio.PredError(f"mode {im.mode!r} is not single-channel 8-bit")
            arr = np.array(im.convert("L") if im.mode == "1" else im, dtype=np.uint8)
    except safeio.PredError:
        raise
    except Exception as e:
        raise safeio.PredError(f"not a readable PNG ({type(e).__name__})") from e
    if arr.shape != shape:
        raise safeio.PredError("decoded to an unexpected shape")
    return arr > 0


def read_predictions(read, query_id: str, shape: tuple[int, int]) -> list[np.ndarray]:
    """The predicted masks of one query, in order: <id>_1.png, <id>_2.png, ... up to the first missing one.

    `read(name)` returns the bytes of a file or raises safeio.PredError("missing").
    Raises safeio.PredError if a mask is unreadable or if the query has no mask file at all.
    """
    masks: list[np.ndarray] = []
    for k in range(1, MAX_MASKS + 1):
        try:
            data = read(mask_name(query_id, k))
        except safeio.PredError as e:
            if str(e) == "missing":
                break
            raise safeio.PredError(f"{mask_name(query_id, k)}: {e}") from None
        try:
            masks.append(read_mask(data, shape))
        except safeio.PredError as e:
            raise safeio.PredError(f"{mask_name(query_id, k)}: {e}") from None
    if not masks:
        raise safeio.PredError(f"{mask_name(query_id, 1)}: missing")
    return masks


def pair_terms(gts: list[np.ndarray], preds: list[np.ndarray] | None) -> list[tuple[int, int]]:
    """(intersection, union) on the canvas for each true mask of a query, after the official pairing.

    `preds=None` (no usable prediction) is treated like the official "no mask generated":
    every true mask is paired with an empty one.
    """
    gt_c = [to_canvas(g) for g in gts]
    if not preds:
        pred_c = [np.zeros((CANVAS, CANVAS), dtype=bool)] * len(gt_c)
    else:
        pred_c = [to_canvas(p) for p in preds[: len(gt_c)]]
        pred_c += [pred_c[-1]] * (len(gt_c) - len(pred_c))
    return [(int((g & p).sum()), int((g | p).sum())) for g, p in zip(gt_c, pred_c)]


def summarize(terms: dict[str, list[tuple[int, int]]], groups: dict[str, list[str]],
              kinds: dict[str, list[str]] | None = None) -> dict:
    """gIoU and cIoU: per group, the mean IoU over its true masks and ΣI/ΣU; then the mean over groups."""
    def stats(ids):
        pairs = [t for i in ids for t in terms[i]]
        ious = [i / u if u > 0 else 1.0 for i, u in pairs]
        inter = sum(i for i, _ in pairs)
        union = sum(u for _, u in pairs)
        return (float(np.mean(ious)) if ious else 0.0), (inter / union if union else 0.0), len(pairs)

    by_group = {}
    for name in sorted(groups):
        g, c, n = stats(groups[name])
        by_group[name] = {"giou": g, "ciou": c, "n_queries": len(groups[name]), "n_masks": n}
    giou = float(np.mean([v["giou"] for v in by_group.values()])) if by_group else 0.0
    ciou = float(np.mean([v["ciou"] for v in by_group.values()])) if by_group else 0.0
    all_g, all_c, n_masks = stats(list(terms))
    out = {"score": giou, "giou": giou, "ciou": ciou,
           "giou_by_subset": {k: v["giou"] for k, v in by_group.items()},
           "ciou_by_subset": {k: v["ciou"] for k, v in by_group.items()},
           "n_queries_by_subset": {k: v["n_queries"] for k, v in by_group.items()},
           "giou_all_masks": all_g, "ciou_all_masks": all_c, "n_masks": n_masks}
    if kinds:
        kg: dict[str, list[str]] = {}
        for i, names in kinds.items():
            for name in names:
                kg.setdefault(name, []).append(i)
        out["giou_by_kind"] = {k: stats(v)[0] for k, v in sorted(kg.items())}
    return out


def _label_index(labels: str) -> dict[str, int]:
    """query id -> number of true masks, from the files <id>_<k>.png of a label directory."""
    counts: dict[str, set[int]] = {}
    for name in os.listdir(labels):
        m = _LABEL.match(name)
        if m:
            counts.setdefault(m["id"], set()).add(int(m["k"]))
    for i, ks in counts.items():
        if ks != set(range(1, len(ks) + 1)):
            raise RuntimeError(f"true masks of {i} are not numbered 1..n: {sorted(ks)}")
    return {i: len(ks) for i, ks in counts.items()}


def load_truth(labels: str, i: int | str, n: int) -> list[np.ndarray]:
    out = []
    for k in range(1, n + 1):
        with Image.open(os.path.join(labels, mask_name(str(i), k))) as im:
            out.append(np.array(im, dtype=np.uint8) > 0)
    return out


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: masks, an image and a group for every query. Returns the query count."""
    labels = os.path.join(heldout_dir, "labels")
    index = _label_index(labels)
    with open(os.path.join(heldout_dir, INPUT_SUBDIR, "queries.json")) as f:
        queries = json.load(f)
    with open(os.path.join(labels, "annotations.json")) as f:
        ann = json.load(f)
    images = set(os.listdir(os.path.join(heldout_dir, INPUT_SUBDIR, "images")))
    ids = {q["id"] for q in queries}
    if (not ids or ids != set(index) or ids != set(ann) or any(q["image"] not in images for q in queries)
            or any(not ann[i].get("subsets") for i in ids) or any(ann[i]["n_masks"] != index[i] for i in ids)):
        raise RuntimeError(f"held-out queries, images, masks and annotations do not match: "
                           f"{len(queries)} queries, {len(index)} with masks, {len(ann)} annotated")
    return len(ids)


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <id>_<k>.png in the opened prediction directory against the true masks of every query.

    `pred_dir_fd=None` means there is no usable prediction directory: every query has no mask.
    Returns (summary, problems); each problem names one query whose masks were taken as empty.
    """
    labels = os.path.join(heldout_dir, "labels")
    index = _label_index(labels)
    if not index:
        raise RuntimeError(f"no masks in {labels}")
    with open(os.path.join(labels, "annotations.json")) as f:
        ann = json.load(f)
    ids = sorted(index)
    groups: dict[str, list[str]] = {}
    for i in ids:
        for name in ann[i]["subsets"]:
            groups.setdefault(name, []).append(i)
    kinds = {i: ann[i]["kinds"] for i in ids} if all("kinds" in ann[i] for i in ids) else None

    def read(name):
        if pred_dir_fd is None:
            raise safeio.PredError("missing")
        return safeio.read_capped(pred_dir_fd, name, MAX_MASK_BYTES)

    terms: dict[str, list[tuple[int, int]]] = {}
    problems: list[str] = []
    for i in ids:
        gts = load_truth(labels, i, index[i])
        try:
            preds = read_predictions(read, i, gts[0].shape)
        except safeio.PredError as e:
            preds = None
            problems.append(str(e))
        terms[i] = pair_terms(gts, preds)
    summary = summarize(terms, groups, kinds)
    summary["n_items"] = len(ids)
    summary["n_unscorable"] = len(problems)
    return summary, problems
