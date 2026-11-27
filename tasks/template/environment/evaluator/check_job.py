"""One validation self-check: the final grader's own grade(), pointed at the validation set.

    python3 check_job.py <submission dir> <scratch dir>        (as root, from server.py)

grade.py and common/ are byte-for-byte the grader's files (check_common.py at the
root of the task checks it), so a self-check runs a pipeline exactly as grading will: same privilege drop, same
sandboxing, same partial scoring of a run that is cut short. Prints one JSON object on its
last line: the grader's result, or {"error": ...}.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
import grade  # noqa: E402
import task_config  # noqa: E402

VAL_DIR = Path("/srv/val")
# The grader's budget scaled from the test set to the validation set (task_config.py).
VAL_BUDGET_SEC = float(task_config.VAL_BUDGET_SEC)


def main() -> int:
    # grade() makes its scratch directory with tempfile: keep it under this job's directory, which
    # server.py removes when the job ends, also when this process is killed (cancel, timeout).
    tempfile.tempdir = str(Path(sys.argv[2]).parent)
    try:
        result = grade.grade(Path(sys.argv[1]), VAL_DIR, Path(sys.argv[2]), budget_sec=VAL_BUDGET_SEC)
    except Exception as e:  # noqa: BLE001
        result = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
