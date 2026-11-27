"""HRSID scoring: COCO mask AP of predicted ship instances. Shared byte-for-byte by the
validation self-check, the final grader and the starter's evaluate.py.

Both sides must report the same number for the same predictions, so this file exists as
identical copies: in the self-check sidecar, in the grader, and next to the starter's
evaluate.py.

Predictions. For every image `<stem>.jpg` the pipeline writes `<stem>.json`:

    {"instances": [{"score": 0.93, "rle": {"size": [800, 800], "counts": "<COCO RLE string>"}}, ...]}

`rle` is a COCO compressed run-length encoding of one instance mask, as returned by
`pycocotools.mask.encode` (with `counts` decoded to a str), `size` is [height, width] of the
image. An image whose file is missing or invalid has no detections: its ships all count as
missed. Only the `MAX_DETS` highest-scoring instances of an image are evaluated (COCO's
maxDets); a file with more than `MAX_INSTANCES_PER_FILE` is invalid.

Score: COCO segm AP averaged over IoU 0.50:0.05:0.95 (the `stats[0]` of pycocotools'
COCOeval with iouType="segm"), one category ("ship"). The other numbers returned (AP50,
AP75, AP by object size, AR, and box AP of the predicted masks' bounding boxes against the
true masks' bounding boxes) are for diagnosis only. A few official annotations are slivers
on the image border whose polygons rasterise to an empty mask; no prediction can match them,
so the ground truth itself scores just under 1 (0.989 on the test set).

Every prediction file is untrusted input read by a privileged process that sits next to
the hidden labels, so nothing here follows a symlink, blocks on a pipe, or trusts a size,
and no run-length encoding reaches pycocotools' C code before it has been decoded and
checked here (a malformed one would make that code write out of bounds).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import stat

import numpy as np

CATEGORY_ID = 1
CATEGORY_NAME = "ship"
MAX_DETS = 100
MAX_INSTANCES_PER_FILE = 1000
MAX_PRED_BYTES = 16 * 1024 * 1024

STAT_NAMES = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")


class PredError(ValueError):
    """A prediction file that cannot be scored. The message is safe to show to its author."""


# Kept under this name so code written against the segmentation tasks' metric reads the same.
MaskError = PredError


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
                raise PredError("path must not contain '..'")
            try:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                raise PredError(f"cannot open {part!r} as a real directory ({e.strerror})") from e
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_capped(dir_fd: int, name: str) -> bytes:
    try:
        # O_NONBLOCK so a planted FIFO returns at once instead of hanging the scorer.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        raise PredError("missing") from None
    except OSError as e:
        raise PredError(f"cannot be opened ({e.strerror})") from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PredError("not a regular file")
        if st.st_size > MAX_PRED_BYTES:
            raise PredError("file too large")
        # Size and read share one fd, and the read is capped: st_size need not be honest.
        chunks, total = [], 0
        while total <= MAX_PRED_BYTES:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > MAX_PRED_BYTES:
            raise PredError("file too large")
        return b"".join(chunks)
    finally:
        os.close(fd)


def rle_counts(s: str) -> list[int]:
    """Decode a COCO compressed RLE string (pycocotools' rleFrString, in Python)."""
    counts: list[int] = []
    p, n = 0, len(s)
    while p < n:
        x, k, more = 0, 0, True
        while more:
            if p >= n:
                raise PredError("truncated RLE counts")
            c = ord(s[p]) - 48
            if not 0 <= c < 64:
                raise PredError("RLE counts contain a character outside '0'..'o'")
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if k > 7:
                raise PredError("RLE count too long")
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def _check_rle(rle, shape: tuple[int, int]) -> dict:
    if not isinstance(rle, dict) or set(rle) != {"size", "counts"}:
        raise PredError('"rle" must be {"size": [H, W], "counts": "<string>"}')
    size, counts = rle["size"], rle["counts"]
    if not (isinstance(size, list) and len(size) == 2 and all(type(v) is int for v in size)):
        raise PredError('"rle.size" must be [height, width]')
    if tuple(size) != shape:
        raise PredError(f'"rle.size" is {size}, expected {list(shape)}')
    if not isinstance(counts, str) or len(counts) > 8 * shape[0] * shape[1]:
        raise PredError('"rle.counts" must be a COCO compressed RLE string')
    runs = rle_counts(counts)
    if any(r < 0 for r in runs) or any(r == 0 for r in runs[1:]) or sum(runs) != shape[0] * shape[1]:
        raise PredError("RLE counts do not cover the image exactly")
    return {"size": [shape[0], shape[1]], "counts": counts.encode("ascii")}


def read_predictions(dir_fd: int, name: str, shape: tuple[int, int]) -> list[tuple[float, dict]]:
    """Read one image's prediction file: a list of (score, checked RLE), best first, at most MAX_DETS."""
    raw = _read_capped(dir_fd, name)
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise PredError(f"not valid JSON ({type(e).__name__})") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("instances"), list):
        raise PredError('expected an object {"instances": [...]}')
    inst = doc["instances"]
    if len(inst) > MAX_INSTANCES_PER_FILE:
        raise PredError(f"{len(inst)} instances, at most {MAX_INSTANCES_PER_FILE} allowed")
    out = []
    for i, d in enumerate(inst):
        if not isinstance(d, dict):
            raise PredError(f"instance {i} is not an object")
        score = d.get("score")
        if type(score) not in (int, float) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise PredError(f"instance {i}: score must be a number in [0, 1]")
        try:
            out.append((float(score), _check_rle(d.get("rle"), shape)))
        except PredError as e:
            raise PredError(f"instance {i}: {e}") from None
    out.sort(key=lambda t: -t[0])
    return out[:MAX_DETS]


def load_gt(path: str) -> dict:
    """The ground truth: a COCO instances file with one category, ship."""
    with open(path) as f:
        gt = json.load(f)
    cats = [c["id"] for c in gt["categories"]]
    if cats != [CATEGORY_ID]:
        raise RuntimeError(f"expected the single category {CATEGORY_ID}, got {cats}")
    return gt


def image_stems(gt: dict) -> dict[str, dict]:
    return {os.path.splitext(im["file_name"])[0]: im for im in gt["images"]}


def _coco_stats(coco_gt, coco_dt, iou_type: str) -> dict:
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_dt, iou_type)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {name: (None if v < 0 else float(v)) for name, v in zip(STAT_NAMES, ev.stats)}


def score_predictions(gt_path: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score <stem>.json in the opened prediction directory against every image of gt_path.

    `pred_dir_fd=None` means there is no usable prediction directory: no image has a detection.
    Returns (summary, problems); each problem names one image whose file was missing or
    invalid (that image counts as having no detections).
    """
    from pycocotools.coco import COCO

    gt = load_gt(gt_path)
    images = image_stems(gt)
    if not images:
        raise RuntimeError(f"no images in {gt_path}")
    dets: list[dict] = []
    problems: list[str] = []
    for stem in sorted(images):
        im = images[stem]
        try:
            if pred_dir_fd is None:
                raise PredError("missing")
            preds = read_predictions(pred_dir_fd, f"{stem}.json", (im["height"], im["width"]))
        except PredError as e:
            problems.append(f"{stem}.json: {e}")
            continue
        for score, rle in preds:
            dets.append({"image_id": im["id"], "category_id": CATEGORY_ID, "segmentation": rle, "score": score})

    from pycocotools import mask as mask_utils
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        # Box AP compares the boxes of the predicted masks with the boxes of the true masks.
        # (The annotated boxes run one pixel past the rasterised polygons, which alone would
        # cost a perfect small mask its box match.)
        box_gt = COCO()
        box_gt.dataset = {**gt, "annotations": [
            {**a, "bbox": [float(v) for v in mask_utils.toBbox(coco_gt.annToRLE(a))]} for a in gt["annotations"]]}
        box_gt.createIndex()
    zero = dict.fromkeys(STAT_NAMES, 0.0)
    if dets:
        with contextlib.redirect_stdout(io.StringIO()):
            # loadRes adds each mask's area and bounding box to the dicts it is given, in place.
            coco_dt = coco_gt.loadRes([dict(d) for d in dets])
            box_dt = box_gt.loadRes([dict(d) for d in dets])
        segm, box = _coco_stats(coco_gt, coco_dt, "segm"), _coco_stats(box_gt, box_dt, "bbox")
    else:
        segm, box = dict(zero), dict(zero)
    mask_ap = max(0.0, segm["AP"] or 0.0)
    metrics = {f"mask_{k}": v for k, v in segm.items() if k in ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR100")}
    metrics.update({f"box_{k}": box[k] for k in ("AP", "AP50", "AP75")})
    summary = {
        "mask_ap": mask_ap,
        "metrics": metrics,
        "n_images": len(images),
        "n_ships": len(gt["annotations"]),
        "n_detections": len(dets),
        "n_unscorable": len(problems),
    }
    return summary, problems


def self_test() -> None:
    """The Python RLE decoder agrees with pycocotools on random masks (run at image build)."""
    from pycocotools import mask as mask_utils
    rng = np.random.default_rng(0)
    for h, w in ((800, 800), (37, 61), (1, 1)):
        for density in (0.0, 0.01, 0.5, 1.0):
            m = np.asfortranarray((rng.random((h, w)) < density).astype(np.uint8))
            r = mask_utils.encode(m)
            s = r["counts"].decode("ascii")
            checked = _check_rle({"size": [h, w], "counts": s}, (h, w))
            assert np.array_equal(mask_utils.decode(checked), m)
            assert sum(rle_counts(s)) == h * w and mask_utils.area(checked) == m.sum()
    for bad in ("", "0", "o", "PPac0" + "\x00", "1" * 20, "\x7f"):
        try:
            _check_rle({"size": [4, 4], "counts": bad}, (4, 4))
        except PredError:
            continue
        raise AssertionError(f"accepted a bad RLE: {bad!r}")


if __name__ == "__main__":
    self_test()
    print("ship_metric self-test ok")
