"""Score a folder of predicted height maps against tiles whose heights you have.

    python3 evaluate.py <pred_dir> <set_dir>

<set_dir> holds `heights/<id>.png` and `masks/<id>.png` (for example /app/data/train); for
every such tile it reads <pred_dir>/<id>.png. This is the same computation the validation
self-check and the final grader use (task_metric.py is a copy of their scoring code), so
numbers from here are directly comparable with theirs. Use it on data whose heights you have,
for example a hold-out you carve from the labelled training tiles.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import safeio
import task_metric


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    pred_dir, set_dir = Path(sys.argv[1]), Path(sys.argv[2])
    tot, problems = task_metric.new_totals(), []
    ids = sorted(p.stem for p in (set_dir / "heights").glob("*.png"))
    for i in ids:
        gt = np.array(Image.open(set_dir / "heights" / f"{i}.png")).astype(np.float32) / 10.0
        mask = np.array(Image.open(set_dir / "masks" / f"{i}.png")) > 0
        try:
            pred = task_metric.read_height_png((pred_dir / f"{i}.png").read_bytes())
        except (OSError, safeio.PredError) as e:
            pred = None
            problems.append(f"{i}.png: {e}")
        task_metric.accumulate(tot, gt, mask, pred)
    summary = task_metric.summarize(tot)
    summary["n_items"] = len(ids)
    if problems:
        summary["problems"] = problems[:10]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
