"""Score a folder of prediction files against a COCO annotation file: mask AP and diagnostics.

    python3 evaluate.py <pred_dir> <annotations.json>

For every image in <annotations.json> it reads <pred_dir>/<image stem>.json. This is the
same computation the validation self-check and the final grader use (ship_metric.py is a
copy of their scoring code), so numbers from here are directly comparable with theirs. Use
it on images whose annotations you have, for example a hold-out you carve from the
training images: write a COCO file with just those images and their annotations.
"""

import json
import os
import sys

import ship_metric


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    pred_dir, annotations = sys.argv[1], sys.argv[2]
    fd = os.open(pred_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        summary, problems = ship_metric.score_predictions(annotations, fd)
    finally:
        os.close(fd)
    if problems:
        summary["problems"] = problems[:10]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
