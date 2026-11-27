#!/usr/bin/env python3
"""Check that the agent side, the self-check service and the grader of this task agree.

    python3 check_common.py [task_dir]        (default: the folder this file is in)

The self-check runs a pipeline with the grader's own code in the grader's own toolchain,
and the agent's image must run the same software, so these must not drift:

  - the scoring code: tests/common/*.py, also in environment/evaluator/common/ and in the
    starter (environment/methods/main/, used by its evaluate.py);
  - tests/grade.py and tests/runner.py, also in environment/evaluator/;
  - the pinned package list, tests/requirements.txt, in all three images;
  - the shared toolchain block of the three Dockerfiles (comments aside);
  - the checksum lists of /opt/checkpoints and /opt/reference in all three images, and,
    once build.py has filled them in, the files themselves.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

T = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent).resolve()
problems: list[str] = []


def same(a: str, b: str) -> None:
    pa, pb = T / a, T / b
    if not pa.is_file() or not pb.is_file() or pa.read_bytes() != pb.read_bytes():
        problems.append(f"differs: {a} vs {b}")


def block(dockerfile: str) -> list[str]:
    lines = (T / dockerfile).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("ARG BASE_IMAGE"))
    end = next(i for i, l in enumerate(lines) if "end of the block shared" in l)
    return [l for l in lines[start:end + 1] if not re.match(r"^\s*#", l)]


for f in sorted((T / "tests/common").glob("*.py")):
    same(f"tests/common/{f.name}", f"environment/evaluator/common/{f.name}")
    same(f"tests/common/{f.name}", f"environment/methods/main/{f.name}")
for f in ("grade.py", "runner.py", "requirements.txt"):
    same(f"tests/{f}", f"environment/evaluator/{f}")
same("tests/requirements.txt", "environment/requirements.txt")
for d in ("environment/Dockerfile", "environment/evaluator/Dockerfile"):
    if block(d) != block("tests/Dockerfile"):
        problems.append(f"differs: the shared toolchain block of {d} vs tests/Dockerfile")

contexts = ("environment", "environment/evaluator", "tests")
n_checked = 0
for sub in ("checkpoints", "reference"):
    for ctx in contexts[1:]:
        same(f"environment/{sub}/SHA256SUMS", f"{ctx}/{sub}/SHA256SUMS")
    for ctx in contexts:
        root = T / ctx / sub
        for line in (root / "SHA256SUMS").read_text().splitlines():
            if not line.strip():
                continue
            want, name = line.split(maxsplit=1)
            p = root / name
            if not p.exists():
                continue          # not built yet: build.py downloads it
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            n_checked += 1
            if h.hexdigest() != want:
                problems.append(f"checksum: {ctx}/{sub}/{name}")

for p in problems:
    print(p)
print(f"{'FAIL' if problems else 'ok'}: common files in sync"
      f" ({n_checked} checkpoint and reference files verified)")
sys.exit(1 if problems else 0)
