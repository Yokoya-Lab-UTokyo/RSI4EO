"""Wire format between a policy and the simulator: JSON requests, JSON + raw-array replies.

A frame is an 8-byte big-endian length followed by that many bytes. A request is one frame of
UTF-8 JSON. A reply is one frame of JSON (with "arrays": [{"name", "dtype", "shape"}, ...])
followed by one frame per array holding its raw C-order bytes.
"""
from __future__ import annotations

import json
import socket
import struct

import numpy as np

MAX_REQUEST = 16 * 1024 * 1024
ALLOWED_DTYPES = {"uint8", "int32", "float16", "float32", "float64"}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("connection closed")
        got += k
    return bytes(buf)


def recv_frame(sock: socket.socket, limit: int | None = None) -> bytes:
    (n,) = struct.unpack(">Q", _recv_exact(sock, 8))
    if limit is not None and n > limit:
        raise ValueError(f"frame of {n} bytes is over the limit")
    return _recv_exact(sock, n)


def send_frame(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack(">Q", len(data)))
    sock.sendall(data)


def send_reply(sock: socket.socket, header: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    arrays = arrays or {}
    header = dict(header, arrays=[{"name": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in arrays.items()])
    send_frame(sock, json.dumps(header).encode())
    for v in arrays.values():
        send_frame(sock, np.ascontiguousarray(v).tobytes())


def recv_reply(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    header = json.loads(recv_frame(sock))
    arrays = {}
    for a in header.pop("arrays", []):
        if a["dtype"] not in ALLOWED_DTYPES:
            raise ValueError(f"unexpected dtype {a['dtype']}")
        arrays[a["name"]] = np.frombuffer(recv_frame(sock), dtype=a["dtype"]).reshape(a["shape"])
    return header, arrays
