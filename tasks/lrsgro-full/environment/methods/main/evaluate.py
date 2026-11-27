"""Score answers against questions whose answers you have: accuracy overall and per level.

    python3 evaluate.py <answers.json> [<reference answers.json>]

The reference defaults to /app/data/train/answers.json; only questions present in both files
are scored. This is the same rule the validation self-check and the final grader use
(task_metric.py is a copy of their scoring code): an answer is correct when it equals the
reference (ignoring case) or when WordNet's path similarity between the two is at least 0.8.
"""

import json
import sys

import task_metric


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    answers = json.load(open(sys.argv[1]))
    refs = json.load(open(sys.argv[2] if len(sys.argv) == 3 else "/app/data/train/answers.json"))
    refs = {q: r for q, r in refs.items() if q in answers}
    summary = task_metric.summarize(refs, answers)
    summary["n_items"] = len(refs)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
