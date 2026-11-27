"""The simulator in-process, on scenes you have: for training and testing a policy.

    from citynav.local import LocalEnv
    env = LocalEnv("/app/data/train")                  # all training episodes
    env = LocalEnv("/app/data/train", episode_ids=[...])
    # then exactly as with citynav.client: env.info(), env.next_batch(...), batch.step(...)
    summary, per_episode = env.results()                # SR, NE, OSR, SPL as the grader computes them

It also serves the episodes over a socket the way the self-check and the grader do, so that a
run.sh can be tried end to end on training episodes:

    python3 -m citynav.local /app/data/train /tmp/sim_inputs [--limit N]
    # then, in another shell: ./run.sh /tmp/sim_inputs /tmp/out
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .client import Batch
from .env import Navigator, load_scenes


class _LocalConn:
    def __init__(self, server):
        self.server = server

    def call(self, req):
        header, arrays = self.server.dispatch(json.loads(json.dumps(req)))
        return header, arrays or {}


def navigator_from_dir(set_dir: str | Path, episode_ids=None, limit: int | None = None, load_gsam: bool = True) -> Navigator:
    d = Path(set_dir)
    episodes = json.loads((d / "episodes.json").read_text())
    if episode_ids is not None:
        keep = set(episode_ids)
        episodes = [e for e in episodes if e["episode_id"] in keep]
    if limit:
        episodes = episodes[:limit]
    scene_info = json.loads((d / "scenes.json").read_text())
    names = sorted({e["scene"] for e in episodes})
    return Navigator(episodes, load_scenes(d / "scenes", names, load_gsam), {n: scene_info[n] for n in names})


class LocalEnv:
    def __init__(self, set_dir="/app/data/train", episode_ids=None, limit=None, load_gsam=True):
        from .server import SimServer           # only its dispatch(), no socket
        self.nav = navigator_from_dir(set_dir, episode_ids, limit, load_gsam)
        self._srv = SimServer.__new__(SimServer)
        self._srv.nav, self._srv.batches = self.nav, {}
        import threading
        self._srv.lock = threading.Lock()
        self._conn = _LocalConn(self._srv)

    def info(self):
        return self._conn.call({"op": "info"})[0]

    def next_batch(self, rgb_size=500, depth_size=0, gsam=False):
        header, arrays = self._conn.call({"op": "next_batch", "rgb_size": rgb_size, "depth_size": depth_size, "gsam": gsam})
        if header["batch"] is None:
            return None
        return Batch(self._conn, header["batch"], header["episodes"], header["active"], arrays)

    def results(self):
        return self.nav.results()


def main(argv):
    import argparse
    import time
    from .server import SimServer
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("input_dir")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    nav = navigator_from_dir(a.set_dir, limit=a.limit)
    out = Path(a.input_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.json").write_text(json.dumps([nav.public(i) for i in range(len(nav.episodes))]))
    (out / "scenes.json").write_text(json.dumps(nav.scene_info))
    srv = SimServer(nav, str(out / "sim.sock")).start()
    print(f"serving {len(nav.episodes)} episodes at {out / 'sim.sock'}; Ctrl-C prints the scores", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    srv.close()
    summary, _ = nav.results()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
