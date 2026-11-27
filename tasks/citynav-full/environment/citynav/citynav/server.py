"""Simulator service: serves a Navigator over a Unix socket (used by the self-check and the grader).

Requests are JSON only (never unpickled). One thread per connection; several policy processes
may connect at once, each working on its own batches.
"""
from __future__ import annotations

import json
import os
import socket
import socketserver
import threading
import uuid

from .env import MAX_DEPTH, MAX_RGB, MAX_STEPS, MOVE_ITERATIONS, BATCH_SIZE, SUCCESS_DIST, Navigator
from .protocol import MAX_REQUEST, recv_frame, send_reply


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        srv: SimServer = self.server.sim
        sock: socket.socket = self.request
        while True:
            try:
                req = json.loads(recv_frame(sock, MAX_REQUEST))
            except (ConnectionError, OSError):
                return
            except Exception as e:  # noqa: BLE001  malformed request
                try:
                    send_reply(sock, {"error": f"bad request: {type(e).__name__}"})
                except OSError:
                    return
                continue
            try:
                header, arrays = srv.dispatch(req)
            except Exception as e:  # noqa: BLE001
                header, arrays = {"error": f"{type(e).__name__}: {e}"}, None
            try:
                send_reply(sock, header, arrays)
            except OSError:
                return


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class SimServer:
    def __init__(self, nav: Navigator, socket_path: str):
        self.nav = nav
        self.path = socket_path
        self.batches: dict[str, dict] = {}
        self.lock = threading.Lock()
        self._server = _Server(socket_path, _Handler)
        self._server.sim = self
        os.chmod(socket_path, 0o666)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)

    def start(self) -> "SimServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def dispatch(self, req: dict):
        op = req.get("op")
        if op == "info":
            return {"n_episodes": len(self.nav.episodes), "batch_size": BATCH_SIZE, "max_steps": MAX_STEPS,
                    "move_iterations": MOVE_ITERATIONS, "success_dist": SUCCESS_DIST,
                    "scenes": self.nav.scene_info}, None
        if op == "next_batch":
            rgb, depth = int(req.get("rgb_size", 0)), int(req.get("depth_size", 0))
            if not (0 <= rgb <= MAX_RGB and 0 <= depth <= MAX_DEPTH):
                raise ValueError(f"rgb_size and depth_size must be 0..{MAX_RGB}")
            gsam = bool(req.get("gsam", False))
            idx = self.nav.take_batch()
            if idx is None:
                return {"batch": None}, None
            token = uuid.uuid4().hex
            with self.lock:
                self.batches[token] = {"idx": idx, "active": list(idx), "opts": (rgb, depth, gsam), "lock": threading.Lock()}
            return ({"batch": token, "episodes": [self.nav.public(i) for i in idx], "active": list(range(len(idx)))},
                    self.nav.observe(idx, rgb, depth, gsam))
        if op == "step":
            with self.lock:
                b = self.batches.get(str(req.get("batch")))
            if b is None:
                raise ValueError("unknown or finished batch")
            actions = req.get("actions")
            if not isinstance(actions, list):
                raise ValueError("actions must be a list")
            with b["lock"]:
                still = self.nav.act(b["active"], actions)
                b["active"] = still
                obs = self.nav.observe(still, *b["opts"])
            pos = {i: k for k, i in enumerate(b["idx"])}
            if not still:
                with self.lock:
                    self.batches.pop(str(req.get("batch")), None)
            return {"active": [pos[i] for i in still]}, obs
        raise ValueError(f"unknown op {op!r}")
