"""One validation self-check: the final grader's own grade(), pointed at the validation images.

    python3 check_job.py <submission dir> <scratch dir>        (as root, from server.py)

grade.py and common/ are byte-for-byte the grader's files (check_common.py checks
it), so a self-check runs a pipeline exactly as grading will: same privilege drop, same
sandboxing, same partial scoring of a run that is cut short. Prints one JSON object on its
last line: the grader's result, or {"error": ...}.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grade  # noqa: E402

VAL_DIR = Path("/srv/val")
# The grader's 4 hours for 1,962 test images, scaled to the 552 validation images.
VAL_BUDGET_SEC = 4051.0


def main() -> int:
    try:
        result = grade.grade(Path(sys.argv[1]), VAL_DIR, Path(sys.argv[2]), budget_sec=VAL_BUDGET_SEC)
    except Exception as e:  # noqa: BLE001
        result = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
