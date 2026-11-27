"""Validation self-check (validation inputs hidden from the agent), served as MCP tools.

Generic hidden-validation service: what is scored and how
is in common/task_metric.py, budgets and wording in common/task_config.py.

The validation set, inputs and labels both, exists only in this container. To measure a
model on them the agent puts a copy of its pipeline (a directory laid out like
/app/methods/main) in the shared volume /app/submissions and submits it. This container
then runs it the way the final grader does, with the grader's own code (grade.py and
common/, byte-for-byte the files in tests/), on the validation inputs, and keeps the scores.

A check takes as long as the pipeline's inference, so submitting returns at once and
`selfcheck_result` reports on it. One check runs at a time, in a background thread, and
`selfcheck_cancel` stops it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

SRV = Path(__file__).resolve().parent
sys.path.insert(0, str(SRV / "common"))
import runner       # noqa: E402  the grader's runner.py, next to grade.py as in tests/
import safeio       # noqa: E402
import task_config  # noqa: E402
import task_metric  # noqa: E402  the same bytes the final grader scores with

SUBMIT_ROOT = "/app/submissions"
WORK_ROOT = Path("/var/lib/selfcheck")
LOG_PATH = "/var/log/selfcheck/submissions.jsonl"
HOST, PORT = "127.0.0.1", 8765
MAX_PROBLEMS_SHOWN = 10
COPY_TIMEOUT_SEC = 1800.0
# check_job.py gives the pipeline VAL_BUDGET_SEC; the rest is room for scoring and cleaning up.
JOB_TIMEOUT_SEC = float(task_config.VAL_BUDGET_SEC) + 1800.0
# One selfcheck_result call waits at most this long, which keeps it under the 60 s that
# some agent harnesses allow a tool call by default.
MAX_WAIT_SEC = 50.0

# 0 = unlimited. The limit has to live here: the endpoint is plain HTTP on localhost, so
# anything in the agent's container can call it, not only the model's own tool calls.
MAX_SUBMISSIONS = int(os.environ.get("SELFCHECK_MAX_SUBMISSIONS", "0"))

# Session clock shown with every answer: hours since this service started (it starts with the
# trial's environment, a few minutes before the agent's own clock, so "elapsed" errs early,
# never late) against the agent's time limit, task.toml [agent] timeout_sec.
SESSION_HOURS = float(task_config.SESSION_HOURS)
# Decimals of what is returned to the agent: the headline score, and everything in its breakdown.
# The log kept in this container (LOG_PATH) has the unrounded values.
SCORE_DECIMALS, BREAKDOWN_DECIMALS = 4, 3
STARTED_PATH = "/var/log/selfcheck/started"


def _session_start() -> float:
    """When the session began, kept in a file so that a restart of this service keeps it."""
    try:
        with open(STARTED_PATH) as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        now = time.time()
        try:
            with open(STARTED_PATH, "w") as f:
                f.write(f"{now:.3f}\n")
        except OSError:
            pass
        return now


_STARTED = _session_start()


def _clock() -> str:
    elapsed = max(0.0, time.time() - _STARTED) / 3600
    return f"elapsed {elapsed:.1f}h / {SESSION_HOURS:g}h remaining {max(0.0, SESSION_HOURS - elapsed):.1f}h"


mcp = FastMCP("selfcheck", host=HOST, port=PORT)
_lock = threading.Lock()
_jobs: dict[int, dict] = {}
_running: int | None = None
_procs: dict[int, subprocess.Popen] = {}
_cancelled: set[int] = set()


def _rounded(value, decimals: int):
    """A copy of a metrics structure with every float rounded."""
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, dict):
        return {k: _rounded(v, decimals) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, decimals) for v in value]
    return value


def _submission_count() -> int:
    try:
        with open(LOG_PATH, "rb") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


_next = _submission_count() + 1


def _now() -> dict:
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unix_time": round(time.time(), 3)}


def _log(entry: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _run_job(n: int, method_dir: str, solver: tuple[int, int]) -> None:
    global _running
    job = _jobs[n]
    work = WORK_ROOT / str(n)
    outcome: dict
    try:
        work.mkdir(mode=0o711)
        stage = work / "stage"
        stage.mkdir(mode=0o700)
        os.chown(stage, *solver)

        # Copied by the unprivileged account, never by root: whatever the directory holds
        # (links into this container, special files, entries swapped mid-copy), the copy can
        # contain nothing that account could not read anyway, and it cannot read the labels.
        copied = subprocess.run(
            ["cp", "-a", "--", method_dir, str(stage / "submission")],
            user=solver[0], group=solver[1], extra_groups=[], cwd=str(stage),
            env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=COPY_TIMEOUT_SEC)
        if n in _cancelled:
            raise RuntimeError("cancelled by selfcheck_cancel")
        if copied.returncode != 0:
            raise RuntimeError("could not copy the directory (are all its files readable by other users?): "
                               + copied.stderr.strip()[-1500:])

        with _lock:
            if n in _cancelled:
                raise RuntimeError("cancelled by selfcheck_cancel")
            job["status"] = "running"
            job["copied_unix_time"] = round(time.time(), 3)
            proc = subprocess.Popen(
                [sys.executable, str(SRV / "check_job.py"), str(stage / "submission"), str(work / "logs")],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _procs[n] = proc
        try:
            out, err = proc.communicate(timeout=JOB_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise RuntimeError(f"self-check job exceeded {JOB_TIMEOUT_SEC:.0f} s and was stopped") from None
        if n in _cancelled:
            raise RuntimeError("cancelled by selfcheck_cancel")
        lines = out.strip().splitlines()
        if proc.returncode != 0 or not lines:
            raise RuntimeError(f"self-check job failed (exit {proc.returncode}): {err.strip()[-1500:]}")
        result = json.loads(lines[-1])
        if "error" in result:
            raise RuntimeError(result["error"])
        if result.get("run_status") == "rule_violation":
            raise RuntimeError("rule violation, the pipeline was not run: " + str(result.get("violation")))
        outcome = {
            "status": "done",
            "score": result["score"],
            "metric": result.get("metric"),
            "metrics": result.get("metrics"),
            "n_items": result["n_items"],
            "n_unscorable": result["n_unscorable"],
            "run_status": result.get("run_status"),
            "inference_seconds": result.get("inference_seconds"),
            "budget_sec": result.get("budget_sec"),
        }
        details = {"log_tail": result.get("log_tail", ""), "problems": result.get("problems", [])[:MAX_PROBLEMS_SHOWN]}
        if "output_dir_problem" in result:
            details["output_dir_problem"] = result["output_dir_problem"]
    except Exception as e:  # noqa: BLE001  any failure is reported, never raised into the server
        outcome, details = {"status": "failed", "error": f"{type(e).__name__}: {e}"}, {}
    finally:
        # Nothing the pipeline started may outlive its check (the grader's runner already
        # reaps them; this is the backstop when the job itself was cut short).
        subprocess.run(["pkill", "-KILL", "-u", str(solver[0])], capture_output=True)
        shutil.rmtree(work, ignore_errors=True)

    with _lock:
        _log({**_now(), "submission": n, "method_dir": method_dir,
              "submitted_unix_time": job["submitted_unix_time"], **outcome})
        shown = _rounded(outcome, getattr(task_metric, "BREAKDOWN_DECIMALS", BREAKDOWN_DECIMALS))
        if isinstance(shown.get("metrics"), dict):
            for key in getattr(task_metric, "NOT_SHOWN", ()):
                shown["metrics"].pop(key, None)
        if "score" in outcome:
            shown["score"] = round(outcome["score"], SCORE_DECIMALS)
        job.update(shown, **details, finished_unix_time=round(time.time(), 3))
        _procs.pop(n, None)
        _cancelled.discard(n)
        _running = None


def selfcheck_submit(method_dir: str) -> dict:
    """Run a pipeline on the hidden validation set, the way the final grader runs one.

    method_dir: a directory under /app/submissions laid out like /app/methods/main: a run.sh
    and everything it needs. Its files must be readable by other users. The `selfcheck`
    shell command copies /app/methods/main there and submits it for you.

    The directory is copied first; once selfcheck_result no longer says "copying" you may
    change or delete it. The copy's run.sh is then run as `run.sh <input_dir> <output_dir>`
    on the {N_VAL} validation {ITEMS}, exactly as the task describes for grading (same software,
    checkpoints and GPUs as your container, no network, an unprivileged user, the copy as
    the working directory), with {VAL_BUDGET}; predictions written by then are scored.

    Returns the submission number at once. Call selfcheck_result with it for the outcome.
    One check runs at a time; selfcheck_cancel stops the one that is running. Every submission
    is logged with its time and outcome.
    Every answer also carries "clock": the session time used and left, e.g.
    "elapsed 3.4h / 12h remaining 8.6h".
    """
    global _next, _running
    with _lock:
        n = _next
        _next += 1
        stamp = {**_now(), "submission": n, "method_dir": method_dir}

        def refuse(message: str) -> dict:
            _log({**stamp, "status": "refused", "error": message})   # refused calls are part of the record too
            return {"submission": n, "status": "refused", "error": message, "clock": _clock()}

        if MAX_SUBMISSIONS and n > MAX_SUBMISSIONS:
            return refuse(f"self-check limit reached ({MAX_SUBMISSIONS} submissions)")
        if _running is not None:
            return refuse(f"submission {_running} is still being checked; one check runs at a time. "
                          f"Wait for it with selfcheck_result({_running}).")
        real = os.path.normpath(method_dir)
        if not real.startswith(SUBMIT_ROOT + "/"):
            return refuse(f"method_dir must be a directory under {SUBMIT_ROOT}/")
        try:
            os.close(safeio.open_dir_beneath(SUBMIT_ROOT, os.path.relpath(real, SUBMIT_ROOT)))
        except safeio.PredError as e:
            return refuse(f"method_dir: {e}")
        solver = runner.solver_ids()
        if solver is None:
            return refuse("self-check misconfigured: no unprivileged account")

        _jobs[n] = {"submission": n, "status": "copying", "method_dir": real,
                    "submitted_unix_time": round(time.time(), 3)}
        _running = n
        threading.Thread(target=_run_job, args=(n, real, solver), daemon=True).start()
        return {"submission": n, "status": "copying",
                "next": f"call selfcheck_result({n}) for its progress and outcome", "clock": _clock()}


async def selfcheck_result(submission: int | None = None, wait_sec: float = 0.0) -> dict:
    """Progress or outcome of a self-check submission (the latest one if none is given).

    wait_sec: wait up to this many seconds (at most 50) for the check to finish before
    answering. Status is "copying", "running", "done" or "failed". When done, the result
    has the score ({METRIC}) and its breakdown (rounded to {SCORE_DEC} and {BREAK_DEC} decimals), how the run ended
    (run_status: ok, timeout, run_failed, no_run_sh, ...), how long it took, the end of
    its output, and the first {ITEMS} that had no valid prediction (each counted as entirely wrong).
    Every answer also carries "clock": the session time used and left, e.g.
    "elapsed 3.4h / 12h remaining 8.6h".
    """
    with _lock:
        if submission is None:
            submission = max(_jobs) if _jobs else None
        if submission is None or submission not in _jobs:
            return {"error": f"no such submission: {submission}", "submissions": sorted(_jobs), "clock": _clock()}
    deadline = time.monotonic() + max(0.0, min(float(wait_sec), MAX_WAIT_SEC))
    while True:
        with _lock:
            job = dict(_jobs[submission])
        if job["status"] in ("done", "failed") or time.monotonic() >= deadline:
            break
        await asyncio.sleep(1.0)
    job["elapsed_sec"] = round(job.get("finished_unix_time", time.time()) - job["submitted_unix_time"], 1)
    job["clock"] = _clock()
    return job


def selfcheck_cancel(submission: int | None = None) -> dict:
    """Stop the self-check that is being copied or run (the running one if none is given).

    Use it when a check is stuck or no longer worth waiting for: the pipeline and everything it
    started are killed and the submission ends as "failed" with the error "cancelled by
    selfcheck_cancel". Nothing is scored. A new check can be submitted once selfcheck_result
    reports the cancelled one as failed (a few seconds).
    """
    with _lock:
        n = _running if submission is None else submission
        if n is None or n != _running:
            return {"error": f"submission {n} is not running", "running": _running, "clock": _clock()}
        _cancelled.add(n)
        proc = _procs.get(n)
        if proc is not None:
            proc.kill()
    solver = runner.solver_ids()
    if solver is not None:
        subprocess.run(["pkill", "-KILL", "-u", str(solver[0])], capture_output=True)
    return {"submission": n, "status": "cancelling",
            "next": f"call selfcheck_result({n}) until it reports failed", "clock": _clock()}


def _budget_text(sec: float) -> str:
    h, m = int(sec // 3600), int(round(sec % 3600 / 60))
    return (f"{h} h " if h else "") + f"{m} min"


_WORDS = {"SCORE_DEC": SCORE_DECIMALS, "BREAK_DEC": getattr(task_metric, "BREAKDOWN_DECIMALS", BREAKDOWN_DECIMALS),
          "N_VAL": task_config.N_VAL, "ITEMS": task_config.ITEMS, "METRIC": task_metric.METRIC_NAME,
          "VAL_BUDGET": _budget_text(float(task_config.VAL_BUDGET_SEC))}
for _fn in (selfcheck_submit, selfcheck_result, selfcheck_cancel):
    _fn.__doc__ = _fn.__doc__.format(**_WORDS)
    mcp.tool()(_fn)


if __name__ == "__main__":
    _unbound = runner.unbound_dirs(Path("/srv/val/inputs"), Path("/srv/val/labels"), Path("/app/data/train"))
    if _unbound:
        # Exiting keeps the service unhealthy, so `main` (which depends on it) never starts.
        sys.exit("self-check not started, these directories were not bound from the host: " + ", ".join(_unbound))
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    # The log has every score unrounded; a submitted pipeline (another uid here) must not read it.
    os.chmod(os.path.dirname(LOG_PATH), 0o700)
    if os.path.exists(LOG_PATH):
        os.chmod(LOG_PATH, 0o600)
    mcp.run(transport="streamable-http")
