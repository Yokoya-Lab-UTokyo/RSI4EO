"""Reading untrusted prediction files next to hidden labels (from the upstream oem_metric.py).

Every prediction file is untrusted input read by a privileged process that sits next to the
hidden labels, so nothing here follows a symlink, blocks on a pipe, or trusts a size.
"""

from __future__ import annotations

import os
import stat


class PredError(ValueError):
    """A prediction that cannot be scored. The message is safe to show to its author."""


def open_dir_beneath(root: str, rel: str) -> int:
    """Open root/rel as a directory fd, refusing a symlink at every component below root."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in rel.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                raise PredError("path must not contain '..'")
            try:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                raise PredError(f"cannot open {part!r} as a real directory ({e.strerror})") from e
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_capped(dir_fd: int, name: str, max_bytes: int) -> bytes:
    """The bytes of a regular file in an opened directory, at most max_bytes of them."""
    try:
        # O_NONBLOCK so a planted FIFO returns at once instead of hanging the scorer.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        raise PredError("missing") from None
    except OSError as e:
        raise PredError(f"cannot be opened ({e.strerror})") from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PredError("not a regular file")
        if st.st_size > max_bytes:
            raise PredError("file too large")
        # Size and read share one fd, and the read is capped: st_size need not be honest.
        chunks, total = [], 0
        while total <= max_bytes:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_bytes:
            raise PredError("file too large")
    finally:
        os.close(fd)
    return b"".join(chunks)
