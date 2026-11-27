"""Run the submitted inference pipeline once, unprivileged, next to labels it must not read.

The process handling (privilege drop, env whitelist, reaping by process group and by uid)
is hardened on purpose; each piece answers an attack that works, so read
the comments before changing anything.
"""

from __future__ import annotations

import os
import pwd
import signal
import stat
import subprocess
import time
from pathlib import Path

# The submission never runs as root: the test labels are root-only files in this container.
SOLVER_ACCOUNT = "solver"

# Some packages bind large directories (models, data) from the host instead of baking them into
# the image; the image then holds a PLACEHOLDER file there. A bind that silently did not happen
# leaves the placeholder or an empty directory, and a run on that is worthless.
BOUND_PARENTS = ("/opt/checkpoints/hf",)


def unbound_dirs(*dirs: Path) -> list[str]:
    """The directories among dirs, and the model folders, that hold nothing but a placeholder."""
    candidates = [Path(d) for d in dirs]
    for parent in BOUND_PARENTS:
        if os.path.isdir(parent):
            candidates += sorted(p for p in Path(parent).iterdir() if p.is_dir())
    missing = []
    for d in candidates:
        if d.is_dir() and not [n for n in os.listdir(d) if n != "PLACEHOLDER"]:
            missing.append(str(d))
    return missing


STATUSES = frozenset({"ok", "timeout", "run_failed", "stray_processes", "unreaped"})

# Only a whitelist of env vars reaches the untrusted submission.
ALLOWED_ENV = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "LD_LIBRARY_PATH",
               "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
               "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
               "PYTHONUNBUFFERED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "QT_QPA_PLATFORM", "MPLBACKEND",
               "NO_ALBUMENTATIONS_UPDATE")


def solver_ids() -> tuple[int, int] | None:
    try:
        e = pwd.getpwnam(SOLVER_ACCOUNT)
    except KeyError:
        return None
    return e.pw_uid, e.pw_gid


def hand_over(tree: Path, solver: tuple[int, int]) -> None:
    """Give the submission tree to the unprivileged account.

    lchown on every entry without following links, so ownership can never be changed on
    something outside the tree (a symlink pointing at the labels stays a symlink the
    solver owns, and the solver still cannot read its target).
    """
    if tree.is_symlink() or not tree.is_dir():
        raise RuntimeError(f"submission dir is not a real directory: {tree}")
    os.lchown(tree, *solver)
    for cur, dirs, files in os.walk(tree):          # os.walk does not descend into links
        for name in dirs + files:
            os.lchown(os.path.join(cur, name), *solver)


def _group_members(pgid: int) -> list[int]:
    """Read /proc, not killpg(pgid, 0): EPERM there proves the group exists, not that it is empty."""
    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                fields = f.read().rsplit(b") ", 1)[1].split()
        except (OSError, IndexError):
            continue
        # Fields after comm: state ppid pgrp ...  A zombie is already dead: it runs nothing
        # and holds nothing, and it lingers whenever the container's PID 1 does not reap.
        if len(fields) > 2 and fields[2] == str(pgid).encode() and fields[0] != b"Z":
            members.append(int(entry))
    return members


def _reap_group(pgid: int) -> list[int]:
    """Kill the process group and wait; returns pids still alive (empty means clean)."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return []
    except PermissionError:
        return _group_members(pgid)           # cannot kill: report, do not swallow
    for _ in range(100):
        if not _group_members(pgid):
            return []
        time.sleep(0.05)
    return _group_members(pgid)


def _uid_processes(uid: int) -> list[int]:
    """Scan by uid, since setsid escapes the process group but cannot change uid."""
    out = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            zombie = False
            with open(f"/proc/{entry}/status", "rb") as f:
                for line in f:
                    if line.startswith(b"State:"):
                        zombie = line.split()[1] == b"Z"
                    elif line.startswith(b"Uid:"):
                        if int(line.split()[1]) == uid and not zombie:     # zombies: see above
                            out.append(int(entry))
                        break
        except (OSError, IndexError, ValueError):
            continue
    return out


def _reap_uid(uid: int) -> list[int]:
    """Kill every process owned by uid; returns pids still alive."""
    if os.getuid() == uid:
        return []                              # killing by uid would kill the grader itself
    for pid in _uid_processes(uid):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for _ in range(100):
        if not _uid_processes(uid):
            return []
        time.sleep(0.05)
    return _uid_processes(uid)


def is_regular_file(path: Path) -> bool:
    """True for a real file; a symlink (which could point at the labels) does not count."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _command(run_sh: Path) -> list[str]:
    """How run.sh gets executed: the way its author would run it.

    With a shebang it is executed directly, so `#!/bin/bash` or `#!/usr/bin/env python3`
    mean what they say (the exec bit is restored first; it does not always survive the
    copy between containers). Without one it is run by bash.
    """
    fd = os.open(run_sh, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        head = os.read(fd, 2)
        if head == b"#!":
            os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) | 0o111)
            return [str(run_sh)]
    finally:
        os.close(fd)
    return ["/bin/bash", str(run_sh)]


def run_submission(submission_dir: Path, images_dir: Path, out_dir: Path, home_dir: Path,
                   budget_sec: float, solver: tuple[int, int], log_file) -> str:
    """Run `run.sh <images_dir> <out_dir>` as the solver account; returns a status in STATUSES.

    stdout/stderr go to `log_file` (a real file, never a pipe: a pipe waits for EOF, so a
    background process holding it open would burn the whole budget).
    """
    env = {k: os.environ[k] for k in ALLOWED_ENV if k in os.environ}
    env["HOME"] = str(home_dir)
    proc = subprocess.Popen(
        [*_command(submission_dir / "run.sh"), str(images_dir), str(out_dir)],
        cwd=str(submission_dir), stdin=subprocess.DEVNULL, stdout=log_file,
        stderr=subprocess.STDOUT, start_new_session=True, env=env,
        user=solver[0], group=solver[1], extra_groups=[])
    pgid = os.getpgid(proc.pid)

    status = "ok"
    try:
        if proc.wait(timeout=budget_sec) != 0:
            status = "run_failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
        _reap_group(pgid)
        proc.wait()

    # Check after timeouts too: forked background processes survive proc.wait().
    if _group_members(pgid):
        if _reap_group(pgid):
            status = "unreaped"
        elif status == "ok":
            status = "stray_processes"

    # Second pass by uid: reap the group first, then catch whatever escaped it.
    if os.getuid() != solver[0] and _uid_processes(solver[0]):
        if _reap_uid(solver[0]):
            status = "unreaped"
        elif status == "ok":
            status = "stray_processes"
    return status
