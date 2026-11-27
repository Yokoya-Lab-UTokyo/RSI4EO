#!/usr/bin/env python3
"""Check that the files this task keeps in more than one place are byte-identical.

    python check_common.py [task dir]        (default: the directory of this script)

The agent's image, the self-check (environment/evaluator/) and the grader (tests/) are built
from three separate contexts. The scoring code, the dependency list and the toolchain part of
the Dockerfiles have to be the same in all of them, or the self-check and the final score
would not be computed the same way. Works on the task as released and on a built task.
"""
import hashlib
import sys
from pathlib import Path

CTX = ("environment", "environment/evaluator", "tests")
MARK_BEGIN, MARK_END = "ARG BASE_IMAGE", "# --- end of the block shared by the three images ---"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shared_block(path: Path) -> bytes:
    lines = path.read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith(MARK_BEGIN))
    end = next(i for i, l in enumerate(lines) if l.startswith(MARK_END))
    return "".join(lines[start:end + 1]).encode()


def main(root: Path) -> int:
    groups = {
        "grade.py": [root / "environment/evaluator/grade.py", root / "tests/grade.py"],
        "runner.py": [root / "environment/evaluator/runner.py", root / "tests/runner.py"],
        ".dockerignore (evaluator, grader)": [root / "environment/evaluator/.dockerignore", root / "tests/.dockerignore"],
        "requirements.txt": [root / c / "requirements.txt" for c in CTX],
        "common/task_config.py": [root / "environment/evaluator/common/task_config.py", root / "tests/common/task_config.py"],
    }
    for f in ("safeio.py", "task_metric.py"):
        groups[f"common/{f}"] = [root / "environment/evaluator/common" / f, root / "tests/common" / f,
                                 root / "environment/methods/main" / f]
    # checkpoints/, reference/ and (where the task has one) the simulator package citynav/
    for sub in ("checkpoints", "reference", "citynav"):
        base = root / "environment" / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(root / "environment")
                groups[str(rel)] = [root / c / rel for c in CTX]
    bad = 0
    for name, paths in groups.items():
        missing = [str(p.relative_to(root)) for p in paths if not p.is_file()]
        if missing:
            print(f"MISSING  {name}: {missing}")
            bad += 1
            continue
        if len({digest(p.read_bytes()) for p in paths}) != 1:
            print(f"DIFFER   {name}")
            bad += 1
    blocks = {digest(shared_block(root / c / "Dockerfile")) for c in CTX}
    if len(blocks) != 1:
        print("DIFFER   the shared block of the three Dockerfiles")
        bad += 1
    print(f"{len(groups) + 1} groups checked, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent))
