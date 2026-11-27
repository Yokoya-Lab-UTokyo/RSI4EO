"""Check that the files this task keeps in several places are still byte-identical.

    python check_common.py

The self-check service (environment/evaluator/) and the grader (tests/) must score with the same
code, and the starter (environment/methods/main/) evaluates with the same metric; the three
images must share the same toolchain. Run this after editing any of these files: if one copy
changes and the others do not, the self-check scores and the final scores no longer come from
the same algorithm. Exits non-zero on any difference.
"""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E, V, T, M = "environment", "environment/evaluator", "tests", "environment/methods/main"
GROUPS = [
    [f"{V}/common/task_metric.py", f"{T}/common/task_metric.py", f"{M}/task_metric.py"],
    [f"{V}/common/safeio.py", f"{T}/common/safeio.py", f"{M}/safeio.py"],
    [f"{V}/common/task_config.py", f"{T}/common/task_config.py"],
    [f"{V}/grade.py", f"{T}/grade.py"],
    [f"{V}/runner.py", f"{T}/runner.py"],
    [f"{E}/requirements.txt", f"{V}/requirements.txt", f"{T}/requirements.txt"],
    [f"{E}/checkpoints/README.md", f"{V}/checkpoints/README.md", f"{T}/checkpoints/README.md"],
    [f"{E}/checkpoints/SHA256SUMS", f"{V}/checkpoints/SHA256SUMS", f"{T}/checkpoints/SHA256SUMS"],
    [f"{E}/reference/README.md", f"{V}/reference/README.md", f"{T}/reference/README.md"],
    [f"{E}/reference/SHA256SUMS", f"{V}/reference/SHA256SUMS", f"{T}/reference/SHA256SUMS"],
    [f"{E}/no_train.py", f"{V}/no_train.py", f"{T}/no_train.py"],
    [f"{E}/no_train_check.py", f"{V}/no_train_check.py", f"{T}/no_train_check.py"],
    [f"{E}/pre_grade.sh", f"{V}/pre_grade.sh", f"{T}/pre_grade.sh"],
]
DOCKERFILES = [f"{E}/Dockerfile", f"{V}/Dockerfile", f"{T}/Dockerfile"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def toolchain(path: Path) -> bytes:
    """The part of a Dockerfile shared by the three images: from the toolchain block to the first WORKDIR."""
    lines = path.read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("# The toolchain block"))
    end = next(i for i, l in enumerate(lines) if l.startswith("WORKDIR"))
    return "".join(lines[start:end]).encode()


def main() -> int:
    bad, checked = [], 0
    for group in GROUPS:
        present = [p for p in group if (HERE / p).exists()]
        if not present:
            continue                      # a group this task does not have
        if len(present) != len(group):
            bad.append(f"missing: {sorted(set(group) - set(present))}")
            continue
        hashes = {p: digest((HERE / p).read_bytes()) for p in group}
        checked += 1
        if len(set(hashes.values())) != 1:
            bad.append("differ: " + ", ".join(group))
    blocks = {p: digest(toolchain(HERE / p)) for p in DOCKERFILES}
    checked += 1
    if len(set(blocks.values())) != 1:
        bad.append("toolchain block of the Dockerfiles differs: " + ", ".join(DOCKERFILES))
    for line in bad:
        print("FAIL", line)
    print(f"{checked} groups checked, {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
