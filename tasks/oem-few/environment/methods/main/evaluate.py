"""Score a folder of predicted masks against a folder of label PNGs: mIoU and per-class IoU.

    python3 evaluate.py <pred_dir> <label_dir>

For every label <label_dir>/<name>.png it reads <pred_dir>/<name>.png. This is the same
computation the validation self-check and the final grader use (oem_metric.py is a copy of
their scoring code), so numbers from here are directly comparable with theirs. Use it on
data whose labels you have, for example a hold-out you carve from the training tiles
or pseudo-labelled tiles.
"""

import json
import os
import sys

import oem_metric


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    pred_dir, label_dir = sys.argv[1], sys.argv[2]
    fd = os.open(pred_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        summary, problems = oem_metric.score_masks(label_dir, fd)
    finally:
        os.close(fd)
    if problems:
        summary["problems"] = problems[:10]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
