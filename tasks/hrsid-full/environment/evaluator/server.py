"""Validation self-check of the hidden-validation variant, served as MCP tools.

The validation images and their annotations exist only in this container. To measure a
model on them the agent puts a copy of its pipeline (a directory laid out like
/app/methods/main) in the shared volume /app/submissions and submits it. This container
then runs it the way the final grader does, with the grader's own code (grade.py and
common/, byte-for-byte the files in tests/), on the validation images, and keeps the scores.

A check takes as long as the pipeline's inference, so submitting returns at once and
`selfcheck_result` reports on it. One check runs at a time, in a background thread.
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
import ship_metric  # noqa: E402  the same bytes the final grader scores with
import runner      # noqa: E402  the grader's runner.py, next to grade.py as in tests/

SUBMIT_ROOT = "/app/submissions"
WORK_ROOT = Path("/var/lib/selfcheck")
LOG_PATH = "/var/log/selfcheck/submissions.jsonl"
HOST, PORT = "127.0.0.1", 8765
MAX_PROBLEMS_SHOWN = 10
COPY_TIMEOUT_SEC = 1800.0
# check_job.py gives the pipeline 4051 s; the rest is room for scoring and cleaning up.
JOB_TIMEOUT_SEC = 4051.0 + 1800.0
# One selfcheck_result call waits at most this long, which keeps it under the 60 s that
# some agent harnesses allow a tool call by default.
MAX_WAIT_SEC = 50.0

# 0 = unlimited. The limit has to live here: the endpoint is plain HTTP on localhost, so
# anything in the agent's container can call it, not only the model's own tool calls.
MAX_SUBMISSIONS = int(os.environ.get("SELFCHECK_MAX_SUBMISSIONS", "0"))

# Session clock shown with every answer: hours since this service started (it starts with the
# trial's environment, a few minutes before the agent's own clock, so "elapsed" errs early,
# never late) against the agent's time limit, task.toml [agent] timeout_sec.
SESSION_HOURS = float(os.environ.get("SELFCHECK_SESSION_HOURS", "12"))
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
        if copied.returncode != 0:
            raise RuntimeError("could not copy the directory (are all its files readable by other users?): "
                               + copied.stderr.strip()[-1500:])

        job["status"] = "running"
        job["copied_unix_time"] = round(time.time(), 3)
        done = subprocess.run([sys.executable, str(SRV / "check_job.py"), str(stage / "submission"), str(work / "logs")],
                              capture_output=True, text=True, timeout=JOB_TIMEOUT_SEC)
        lines = done.stdout.strip().splitlines()
        if done.returncode != 0 or not lines:
            raise RuntimeError(f"self-check job failed (exit {done.returncode}): {done.stderr.strip()[-1500:]}")
        result = json.loads(lines[-1])
        if "error" in result:
            raise RuntimeError(result["error"])
        outcome = {
            "status": "done",
            "mask_ap": round(result["mask_ap"], 6),
            "metrics": {k: (None if v is None else round(v, 6)) for k, v in result["metrics"].items()},
            "n_images": result["n_images"],
            "n_detections": result["n_detections"],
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
        job.update(outcome, **details, finished_unix_time=round(time.time(), 3))
        _log({**_now(), "submission": n, "method_dir": method_dir,
              "submitted_unix_time": job["submitted_unix_time"], **outcome})
        _running = None


@mcp.tool()
def selfcheck_submit(method_dir: str) -> dict:
    """Run a pipeline on the hidden validation images, the way the final grader runs one.

    method_dir: a directory under /app/submissions laid out like /app/methods/main: a run.sh
    and everything it needs. Its files must be readable by other users. The `selfcheck`
    shell command copies /app/methods/main there and submits it for you.

    The directory is copied first; once selfcheck_result no longer says "copying" you may
    change or delete it. The copy's run.sh is then run as `run.sh <input_dir> <output_dir>`
    on the 552 validation images, exactly as the task describes for grading (same software,
    checkpoints and GPUs as your container, no network, an unprivileged user, the copy as
    the working directory), with 1 hour 8 minutes; prediction files written by then are scored.

    Returns the submission number at once. Call selfcheck_result with it for the outcome.
    One check runs at a time. Every submission is logged with its time and outcome.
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
            os.close(ship_metric.open_dir_beneath(SUBMIT_ROOT, os.path.relpath(real, SUBMIT_ROOT)))
        except ship_metric.PredError as e:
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


@mcp.tool()
async def selfcheck_result(submission: int | None = None, wait_sec: float = 0.0) -> dict:
    """Progress or outcome of a self-check submission (the latest one if none is given).

    wait_sec: wait up to this many seconds (at most 50) for the check to finish before
    answering. Status is "copying", "running", "done" or "failed". When done, the result
    has the COCO mask AP ("mask_ap"), diagnostics ("metrics": mask AP at IoU 0.50 and 0.75,
    by ship size, recall at 100 detections, box AP of the masks' boxes), how the run ended
    (run_status: ok, timeout, run_failed, no_run_sh, ...), how long it took, the end of
    its output, and the first images without a valid prediction file (each counted as
    having no detections).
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


if __name__ == "__main__":
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    mcp.run(transport="streamable-http")
