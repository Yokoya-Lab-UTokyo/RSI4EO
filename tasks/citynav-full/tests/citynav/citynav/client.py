"""Policy side of the CityNav simulator.

    from citynav.client import connect
    env = connect(input_dir)                 # the <input_dir> run.sh is given
    info = env.info()                        # episode count, limits, public scene data
    while (batch := env.next_batch(rgb_size=500, depth_size=256, gsam=True)) is not None:
        while batch.active:                  # positions (in batch.episodes) still flying
            obs = batch.obs                  # arrays, one row per active episode, same order
            actions = [{"goal": [x, y]} ...] or {"stop": True, "final": [x, y]} per active episode
            batch.step(actions)

`citynav.local.LocalEnv` offers the same `info()` / `next_batch()` / Batch API on the training
scenes, without a socket, and with the targets, for training and testing a policy.
"""
from __future__ import annotations

import json
import os
import socket

from .protocol import recv_reply, send_frame


class SimError(RuntimeError):
    pass


class Batch:
    def __init__(self, conn, token, episodes, active, obs):
        self._conn, self.token = conn, token
        self.episodes = episodes                 # public data of every episode of the batch
        self.active = active                     # indices into episodes, still flying
        self.obs = obs                           # observations of the active ones, in that order

    def step(self, actions: list[dict]) -> None:
        if len(actions) != len(self.active):
            raise ValueError(f"{len(actions)} actions for {len(self.active)} active episodes")
        header, arrays = self._conn.call({"op": "step", "batch": self.token, "actions": [_jsonable(a) for a in actions]})
        self.active, self.obs = header["active"], arrays


class Connection:
    def __init__(self, path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)

    def call(self, req: dict):
        send_frame(self.sock, json.dumps(req).encode())
        header, arrays = recv_reply(self.sock)
        if "error" in header:
            raise SimError(header["error"])
        return header, arrays

    def info(self) -> dict:
        return self.call({"op": "info"})[0]

    def next_batch(self, rgb_size: int = 500, depth_size: int = 0, gsam: bool = False) -> Batch | None:
        header, arrays = self.call({"op": "next_batch", "rgb_size": rgb_size, "depth_size": depth_size, "gsam": gsam})
        if header["batch"] is None:
            return None
        return Batch(self, header["batch"], header["episodes"], header["active"], arrays)

    def close(self) -> None:
        self.sock.close()


def connect(input_dir: str) -> Connection:
    return Connection(os.path.join(input_dir, "sim.sock"))


def _jsonable(a):
    if isinstance(a, dict):
        return {k: _jsonable(v) for k, v in a.items()}
    if isinstance(a, (list, tuple)):
        return [_jsonable(v) for v in a]
    if hasattr(a, "tolist"):
        return a.tolist()
    return a
