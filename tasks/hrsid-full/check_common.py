#!/usr/bin/env python3
"""Check that the files the agent side, the validation self-check and the grader must share
are byte-for-byte identical in this package.

    python3 check_common.py [--built]

The self-check scores with the grader's own code, so a drifting copy would make the
validation score and the final score two different measurements. With --built, also check
that the wheels, checkpoints and reference code that build.py put into the three build
contexts match their SHA256SUMS and are the same in all three.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
CONTEXTS = ["environment", "environment/evaluator", "tests"]
IDENTICAL = [
    ["tests/common/ship_metric.py", "environment/evaluator/common/ship_metric.py", "environment/methods/main/ship_metric.py"],
    ["tests/grade.py", "environment/evaluator/grade.py"],
    ["tests/runner.py", "environment/evaluator/runner.py"],
    *[[f"{c}/{f}" for c in CONTEXTS] for f in (
        "requirements.txt", "requirements-det.txt", "wheels/SHA256SUMS",
        "checkpoints/README.md", "checkpoints/SHA256SUMS", "reference/README.md", "reference/SHA256SUMS")],
]
BLOCK = re.compile(r"ARG BASE_IMAGE.*?# --- end of the block shared", re.S)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_tree(root: Path) -> list[str]:
    """Every file under root listed in root/SHA256SUMS with that hash, and nothing else."""
    want = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        want[rel[2:] if rel.startswith("./") else rel] = digest
    have = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    errors = [f"{root}: missing {r}" for r in sorted(set(want) - have)]
    errors += [f"{root}: not in SHA256SUMS: {r}" for r in sorted(have - set(want))]
    errors += [f"{root}: hash differs: {r}" for r in sorted(set(want) & have) if sha256(root / r) != want[r]]
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built", action="store_true", help="also check the wheels, checkpoints and reference trees")
    a = ap.parse_args()
    errors = []
    for group in IDENTICAL:
        if len({(PKG / f).read_bytes() for f in group}) != 1:
            errors.append("differ: " + ", ".join(group))
    # The toolchain block of the three Dockerfiles (base image, apt, pip, checkpoints, reference
    # code, the solver account) must be the same apart from comments.
    blocks = []
    for c in CONTEXTS:
        m = BLOCK.search((PKG / c / "Dockerfile").read_text())
        if not m:
            errors.append(f"{c}/Dockerfile: shared block not found")
            continue
        blocks.append(re.sub(r"(?m)^#.*\n", "", m.group(0)))
    if len(set(blocks)) > 1:
        errors.append("the shared blocks of the three Dockerfiles differ")
    if a.built:
        for sub in ("wheels", "checkpoints", "reference"):
            for c in CONTEXTS:
                errors += check_tree(PKG / c / sub)
    for e in errors:
        print(e)
    print("check_common:", "OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
