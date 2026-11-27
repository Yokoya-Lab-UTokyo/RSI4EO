"""Score a folder of predicted masks against queries whose masks you have: gIoU and cIoU.

    python3 evaluate.py <pred_dir> [<label_dir>]

For every query with a <pred_dir>/<id>_1.png it reads the true masks <label_dir>/<id>_<k>.png
(default /app/data/train/labels) and pairs them with <pred_dir>/<id>_1.png, <id>_2.png, ...
exactly as the self-check and the final grader do (task_metric.py is a copy of their scoring
code). Two differences: all queries scored here form one group, as on the validation set
(the test score is the mean over nine subsets of the test queries); and a query without any
predicted mask is skipped here, whereas the self-check and the grader count it as all wrong.
Use it on data whose masks you have, for example labelled training queries you did not train on.
"""

import json
import re
import sys
from pathlib import Path

import safeio
import task_metric


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    pred_dir = Path(sys.argv[1])
    label_dir = Path(sys.argv[2] if len(sys.argv) == 3 else "/app/data/train/labels")
    ids = sorted({m[1] for p in pred_dir.glob("*_1.png") if (m := re.match(r"^(.+)_1\.png$", p.name))})
    terms, problems = {}, 0
    for i in ids:
        n = 0
        while (label_dir / task_metric.mask_name(i, n + 1)).exists():
            n += 1
        if n == 0:
            continue
        gts = task_metric.load_truth(str(label_dir), i, n)
        try:
            preds = task_metric.read_predictions(lambda name: _read(pred_dir / name), i, gts[0].shape)
        except safeio.PredError as e:
            preds = None
            problems += 1
            print(e, file=sys.stderr)
        terms[i] = task_metric.pair_terms(gts, preds)
    summary = task_metric.summarize(terms, {"all": list(terms)})
    summary["n_items"] = len(terms)
    summary["n_unscorable"] = problems
    print(json.dumps(summary, indent=2))
    return 0


def _read(path: Path) -> bytes:
    if not path.exists():
        raise safeio.PredError("missing")
    return path.read_bytes()


if __name__ == "__main__":
    sys.exit(main())
