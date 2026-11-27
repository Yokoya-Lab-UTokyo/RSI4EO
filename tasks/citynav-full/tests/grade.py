"""Final grader: run the submitted pipeline on the hidden test inputs; reward = the task's score.

Generic grader (tests/grade.py): everything specific to a
dataset is in task_metric.py (what the inputs and labels are, how predictions are scored)
and task_config.py (budgets), both next to this file in common/.

The submission is `/app/methods/main` as the agent left it. It is run exactly once:

    run.sh <dir of test inputs> <dir to write predictions into>

(executed as written when it has a shebang, by bash otherwise) as an unprivileged account,
and its predictions are scored with the same code as the validation self-check.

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
import runner       # noqa: E402
import safeio       # noqa: E402
import task_config  # noqa: E402
import task_metric  # noqa: E402  shared byte-for-byte with the validation self-check

# Hardcoded on purpose: never read the budget from the environment or the command line.
INFERENCE_BUDGET_SEC = float(task_config.INFERENCE_BUDGET_SEC)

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


def grade(submission_dir: Path, heldout_dir: Path, log_dir: Path,
          budget_sec: float = INFERENCE_BUDGET_SEC) -> dict:
    # Clear planted files before anything that can fail.
    log_dir.mkdir(parents=True, exist_ok=True)
    for name in PREPLANTED:
        p = log_dir / name
        if p.is_symlink() or p.is_file():
            p.unlink()

    # The sealed set must be complete before any score is trusted.
    images = heldout_dir / task_metric.INPUT_SUBDIR
    unbound = runner.unbound_dirs(images, heldout_dir / "labels", Path("/app/data/train"))
    if unbound:
        raise RuntimeError("these directories were not bound from the host: " + ", ".join(unbound))
    n_tiles = task_metric.check_heldout(str(heldout_dir))

    # Environment faults, not a bad submission: fail loud rather than emit a fake 0.
    if submission_dir.is_symlink() or not submission_dir.is_dir():
        raise RuntimeError(f"submission dir missing or not a directory: {submission_dir}")
    solver = runner.solver_ids()
    if solver is None:
        raise RuntimeError("privilege-drop account 'solver' missing; refusing to grade as root")
    if os.getuid() != 0:
        raise RuntimeError("the grader must start as root to drop privileges for the submission")

    # Fail-closed: from here a 0 is on disk no matter how grading dies.
    _write_reward(log_dir, task_metric.FAIL_SCORE)

    result: dict = {"reward": task_metric.FAIL_SCORE, "n_items": n_tiles, "budget_sec": budget_sec}
    root = Path(tempfile.mkdtemp(prefix="grade_"))
    try:
        root.chmod(0o755)
        work = root / "work"            # the solver's HOME and scratch; `root` itself stays ours,
        out = work / "out"              # so `work` cannot be swapped for a link behind our back
        out.mkdir(parents=True)
        for d in (work, out):
            os.chown(d, *solver)
            d.chmod(0o700)

        if hasattr(task_metric, "clean_submission"):
            # Files the task does not accept in a submission and removes instead of refusing it.
            result["removed_files"] = task_metric.clean_submission(submission_dir)
        violation = task_metric.check_submission(submission_dir) if hasattr(task_metric, "check_submission") else None
        if violation:
            # A rule the task checks on the submitted files themselves (e.g. no trained weights):
            # the pipeline is not run and the run keeps the fail score.
            result["run_status"] = status = "rule_violation"
            result["violation"] = violation
        elif not runner.is_regular_file(submission_dir / "run.sh"):
            result["run_status"] = "no_run_sh"
            status = "no_run_sh"
        else:
            runner.hand_over(submission_dir, solver)
            # A closed-loop task serves its sealed simulator to the pipeline while it runs; the
            # pipeline then gets the simulator's input directory instead of the sealed inputs.
            sim = task_metric.open_simulation(str(heldout_dir), root) if hasattr(task_metric, "open_simulation") else None
            started = time.monotonic()
            try:
                with open(root / "run.log", "w+b") as log:
                    status = runner.run_submission(submission_dir, sim.input_dir if sim else images, out, work,
                                                   budget_sec, solver, log)
                    log.seek(0, os.SEEK_END)
                    log.seek(max(0, log.tell() - LOG_TAIL_CHARS))
                    result["log_tail"] = log.read().decode("utf-8", errors="replace")
            finally:
                if sim is not None:
                    sim.close()
            result["inference_seconds"] = round(time.monotonic() - started, 1)
            result["run_status"] = status

        # Re-assert the 0: nothing the submission wrote into the shared log dir survives.
        _write_reward(log_dir, task_metric.FAIL_SCORE)

        if status == "unreaped":
            # Submission processes are still alive: nothing read from here on can be trusted.
            _safe_write(log_dir / "metrics.json", json.dumps(result, indent=2))
            raise RuntimeError("submission left unkillable processes; refusing to score")

        if status == "rule_violation":
            _safe_write(log_dir / "metrics.json", json.dumps(result, indent=2, ensure_ascii=False))
            return result
        if status == "no_run_sh":
            dir_fd = None
        else:
            # `out` belongs to the solver, so it may have been replaced by a link to the
            # labels; open it without following one. A timeout or a non-zero exit still
            # gets its finished masks scored, with every missing tile counted as wrong.
            try:
                dir_fd = safeio.open_dir_beneath(str(work), "out")
            except safeio.PredError as e:
                dir_fd = None
                result["output_dir_problem"] = str(e)
        try:
            summary, problems = task_metric.score(str(heldout_dir), dir_fd)
        finally:
            if dir_fd is not None:
                os.close(dir_fd)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    reward = summary["score"]
    lo, hi = task_metric.SCORE_RANGE
    if not (math.isfinite(reward) and lo <= reward <= hi):
        raise RuntimeError(f"computed score {reward!r} is not a finite number in [{lo}, {hi}]")
    if summary["n_items"] != n_tiles:
        raise RuntimeError(f"scored {summary['n_items']} items, expected {n_tiles}")

    result.update(reward=reward, score=reward, metric=task_metric.METRIC_NAME, metrics=summary,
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
