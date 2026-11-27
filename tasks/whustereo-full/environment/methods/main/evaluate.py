"""Score a folder of predicted disparity maps against ground truth you have: 1 - D1, D1, EPE.

    python3 evaluate.py <pred_dir> <set_dir>

<set_dir> holds `labels/<id>.tif` (for example /app/data/train); for every label it reads
<pred_dir>/<id>.tif. This is the same computation the validation self-check and the final
grader use (task_metric.py is a copy of their scoring code), so numbers from here are directly
comparable with theirs. Use it on pairs whose ground truth you have, for example a hold-out you
carve from the labelled training pairs. Every labelled pair without a map in <pred_dir> counts
as entirely wrong, as in grading.
"""

import json
import os
import sys

import task_metric


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    pred_dir, set_dir = sys.argv[1], sys.argv[2]
    fd = os.open(pred_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        summary, problems = task_metric.score(set_dir, fd)
    finally:
        os.close(fd)
    if problems:
        summary["problems"] = problems[:10]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
