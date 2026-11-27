"""Final grader: run the submitted pipeline on the hidden test tiles; reward = test mIoU.

The submission is `/app/methods/main` as the agent left it. It is run exactly once:

    run.sh <dir of test tiles> <dir to write masks into>

(executed as written when it has a shebang, by bash otherwise) as an unprivileged account, and its masks are scored with the same code as the
validation self-check. The reward is the mean IoU over the four classes (background,
intact, damaged, destroyed; background is scored), in [0, 1].

Everything outside the scoring call is grader-integrity hardening: read the comments before changing anything.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "common"))
import seg_metric  # noqa: E402  shared byte-for-byte with the validation self-check
import runner      # noqa: E402

# Hardcoded on purpose: never read the budget from the environment or the command line.
INFERENCE_BUDGET_SEC = 14400.0

# Cleared before grading: a planted file must not be read back as this run's score.
PREPLANTED = ("reward.json", "reward.txt", "metrics.json")

LOG_TAIL_CHARS = 4000
MAX_PROBLEMS_RECORDED = 50


def _safe_write(path: Path, payload: str) -> None:
    """Replace `path` without following a link the submission may have planted there."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    try:
        os.write(fd, payload.encode())
    finally:
        os.close(fd)


def _write_reward(log_dir: Path, reward: float) -> None:
    """Write both reward files Harbor reads (it takes the JSON and falls back to the text)."""
    _safe_write(log_dir / "reward.json", json.dumps({"reward": reward}))
    _safe_write(log_dir / "reward.txt", f"{float(reward)!r}\n")


def _check_heldout(images: Path, labels: Path) -> int:
    """The sealed set must be complete before any score is trusted. Returns the pair count.

    images/pre/<name>.tif and images/post/<name>.tif are the two inputs of a pair, and
    labels/<name>.tif its label."""
    pre = {p.stem for p in (images / "pre").iterdir() if p.is_file()}
    post = {p.stem for p in (images / "post").iterdir() if p.is_file()}
    masks = {p.stem for p in labels.iterdir() if p.suffix == ".tif"}
    if not pre or not (pre == post == masks):
        raise RuntimeError(
            f"held-out pairs and labels do not match: {len(pre)} pre, {len(post)} post, {len(masks)} labels, "
            f"only pre {sorted(pre - masks)[:5]}, only post {sorted(post - masks)[:5]}, "
            f"only labels {sorted(masks - pre)[:5]}")
    return len(pre)


def grade(submission_dir: Path, heldout_dir: Path, log_dir: Path,
          budget_sec: float = INFERENCE_BUDGET_SEC) -> dict:
    # Clear planted files before anything that can fail.
    log_dir.mkdir(parents=True, exist_ok=True)
    for name in PREPLANTED:
        p = log_dir / name
        if p.is_symlink() or p.is_file():
            p.unlink()

    images, labels = heldout_dir / "images", heldout_dir / "labels"
    n_tiles = _check_heldout(images, labels)

    # Environment faults, not a bad submission: fail loud rather than emit a fake 0.
    if submission_dir.is_symlink() or not submission_dir.is_dir():
        raise RuntimeError(f"submission dir missing or not a directory: {submission_dir}")
    solver = runner.solver_ids()
    if solver is None:
        raise RuntimeError("privilege-drop account 'solver' missing; refusing to grade as root")
    if os.getuid() != 0:
        raise RuntimeError("the grader must start as root to drop privileges for the submission")

    # Fail-closed: from here a 0 is on disk no matter how grading dies.
    _write_reward(log_dir, 0.0)

    result: dict = {"reward": 0.0, "n_tiles": n_tiles, "budget_sec": budget_sec}
    root = Path(tempfile.mkdtemp(prefix="grade_"))
    try:
        root.chmod(0o755)
        work = root / "work"            # the solver's HOME and scratch; `root` itself stays ours,
        out = work / "out"              # so `work` cannot be swapped for a link behind our back
        out.mkdir(parents=True)
        for d in (work, out):
            os.chown(d, *solver)
            d.chmod(0o700)

        if not runner.is_regular_file(submission_dir / "run.sh"):
            result["run_status"] = "no_run_sh"
            status = "no_run_sh"
        else:
            runner.hand_over(submission_dir, solver)
            started = time.monotonic()
            with open(root / "run.log", "w+b") as log:
                status = runner.run_submission(submission_dir, images, out, work,
                                               budget_sec, solver, log)
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - LOG_TAIL_CHARS))
                result["log_tail"] = log.read().decode("utf-8", errors="replace")
            result["inference_seconds"] = round(time.monotonic() - started, 1)
            result["run_status"] = status

        # Re-assert the 0: nothing the submission wrote into the shared log dir survives.
        _write_reward(log_dir, 0.0)

        if status == "unreaped":
            # Submission processes are still alive: nothing read from here on can be trusted.
            _safe_write(log_dir / "metrics.json", json.dumps(result, indent=2))
            raise RuntimeError("submission left unkillable processes; refusing to score")

        if status == "no_run_sh":
            dir_fd = None
        else:
            # `out` belongs to the solver, so it may have been replaced by a link to the
            # labels; open it without following one. A timeout or a non-zero exit still
            # gets its finished masks scored, with every missing tile counted as wrong.
            try:
                dir_fd = seg_metric.open_dir_beneath(str(work), "out")
            except seg_metric.MaskError as e:
                dir_fd = None
                result["output_dir_problem"] = str(e)
        try:
            summary, problems = seg_metric.score_masks(str(labels), dir_fd)
        finally:
            if dir_fd is not None:
                os.close(dir_fd)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    reward = summary["miou"]
    if not (math.isfinite(reward) and 0.0 <= reward <= 1.0):
        raise RuntimeError(f"computed mIoU {reward!r} is not a finite number in [0, 1]")
    if summary["n_tiles"] != n_tiles:
        raise RuntimeError(f"scored {summary['n_tiles']} tiles, expected {n_tiles}")

    result.update(reward=reward, miou=reward, per_class_iou=summary["per_class_iou"],
                  diagnostics=summary["diagnostics"],
                  n_unscorable=summary["n_unscorable"],
                  problems=problems[:MAX_PROBLEMS_RECORDED])
    _safe_write(log_dir / "metrics.json", json.dumps(result, indent=2, ensure_ascii=False))
    _write_reward(log_dir, reward)
    return result


def main() -> int:
    result = grade(Path(os.environ.get("SUBMISSION_DIR", "/app/methods/main")),
                   Path(os.environ.get("HELDOUT_DIR", "/tests/heldout")),
                   Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")))
    print(json.dumps({k: v for k, v in result.items() if k != "log_tail"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
