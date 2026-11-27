"""The CityNav navigation episodes, run in batches, and their scoring.

The protocol is the official CityNav evaluation (github.com/water-cookie/citynav,
gsamllavanav/evaluate.py run_episodes_batch, eval_goal_predictor; main_goal_predictor.py with
--altitude 50 --eval_batch_size 200 --eval_max_timestep 20, move_iteration 5, success_dist 20):

* episodes run in batches of BATCH_SIZE, all episodes of a batch step together;
* every step the policy sees the batch's observations and answers, per episode still flying,
  either a goal point (x, y) or stop. A goal point makes the drone take MOVE_ITERATIONS
  discrete actions of the official lookahead mover towards it (each: 5 m forward or a 30 degree
  turn) at its constant altitude, 50 m above ground;
* after MAX_STEPS moves an episode must stop. A stop may still carry a `final` point (it is
  checked and counted when outside the view, as before), but it does not enter the score;
* scored on the distance from the drone's own final position to the target in the ground plane:
  success within SUCCESS_DIST metres, as GeoNav (arXiv 2504.09587, App. A) and ViSA
  (arXiv 2603.08007) score CityNav.

Metrics: SR (success rate, the score), NE (mean distance from the drone's final position to the
target, m), OSR (oracle success: some visited position within SUCCESS_DIST), SPL (success
weighted by start-to-target distance over max(that, path flown)).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .geometry import Pose, move_towards
from .render import Scene

BATCH_SIZE = 200
MAX_STEPS = 20
MOVE_ITERATIONS = 5
SUCCESS_DIST = 20.0
MAX_RGB = 1000
MAX_DEPTH = 1000
PUBLIC_KEYS = ("episode_id", "scene", "description", "target", "landmarks", "surroundings", "start_pose")


class Navigator:
    """Holds the episodes (with their targets) and the scenes; hands out batches; scores."""

    def __init__(self, episodes: list[dict], scenes: dict[str, Scene], scene_info: dict[str, dict]):
        self.episodes = episodes
        self.scenes = scenes
        self.scene_info = scene_info              # public per-scene data: bounds, ground level, landmarks
        self.lock = threading.Lock()
        self.next_index = 0
        n = len(episodes)
        self.state = [None] * n                   # per episode: dict of the run, once started

    # ---- batches -------------------------------------------------------------------------------
    def take_batch(self) -> list[int] | None:
        with self.lock:
            if self.next_index >= len(self.episodes):
                return None
            idx = list(range(self.next_index, min(self.next_index + BATCH_SIZE, len(self.episodes))))
            self.next_index = idx[-1] + 1
            for i in idx:
                p = Pose(*self.episodes[i]["start_pose"])
                self.state[i] = {"pose": p, "visited": [p], "path": 0.0, "steps": 0, "done": False,
                                 "final": None, "final_invalid": False}
            return idx

    def public(self, i: int) -> dict:
        e = self.episodes[i]
        return {k: e[k] for k in PUBLIC_KEYS}

    def observe(self, idx: list[int], rgb_size: int, depth_size: int, gsam: bool) -> dict[str, np.ndarray]:
        """Observations of episodes idx at their current poses."""
        poses = [self.state[i]["pose"] for i in idx]
        out = {"pose": np.array(poses, np.float64).reshape(len(idx), 4),
               "step": np.array([self.state[i]["steps"] for i in idx], np.int32)}
        if rgb_size:
            out["rgb"] = np.stack([self.scenes[self.episodes[i]["scene"]].crop_rgb(p, rgb_size) for i, p in zip(idx, poses)]) \
                if idx else np.zeros((0, rgb_size, rgb_size, 3), np.uint8)
        if depth_size:
            out["depth"] = np.stack([self.scenes[self.episodes[i]["scene"]].crop_depth(p, depth_size) for i, p in zip(idx, poses)]) \
                if idx else np.zeros((0, depth_size, depth_size), np.float32)
        if gsam:
            t, s = [], []
            for i, p in zip(idx, poses):
                sc, e = self.scenes[self.episodes[i]["scene"]], self.episodes[i]
                t.append(sc.gsam_view(p, [e["target"]]))
                s.append(sc.gsam_view(p, e["surroundings"]))
            out["gsam_target"] = np.stack(t) if t else np.zeros((0, 240, 240), np.float16)
            out["gsam_surroundings"] = np.stack(s) if s else np.zeros((0, 240, 240), np.float16)
        return out

    def act(self, idx: list[int], actions: list[dict]) -> list[int]:
        """Apply one action per episode in idx (all must be flying); returns those still flying."""
        if len(actions) != len(idx):
            raise ValueError(f"{len(actions)} actions for {len(idx)} episodes")
        for i, a in zip(idx, actions):
            st = self.state[i]
            if st["done"]:
                raise ValueError(f"episode {self.episodes[i]['episode_id']} has already stopped")
            stop = bool(a.get("stop", False)) if isinstance(a, dict) else False
            goal = a.get("goal") if isinstance(a, dict) else None
            if not stop and st["steps"] >= MAX_STEPS:
                stop, goal = True, None           # out of moves: the episode ends where it is
            if not stop and not _point(goal):
                stop = True                       # an unusable action stops the drone
            if stop:
                st["done"] = True
                fin = a.get("final") if isinstance(a, dict) else None
                if fin is not None:
                    if _point(fin) and self._in_view(i, fin):
                        st["final"] = (float(fin[0]), float(fin[1]))
                    else:
                        st["final_invalid"] = True
                continue
            pose, path = move_towards(st["pose"], goal, MOVE_ITERATIONS)
            prev = st["pose"]
            for p in path:
                st["path"] += float(np.hypot(p.x - prev.x, p.y - prev.y))
                prev = p
            st["pose"] = pose
            st["visited"].append(pose)
            st["steps"] += 1
        return [i for i in idx if not self.state[i]["done"]]

    def _in_view(self, i: int, xy) -> bool:
        st, sc = self.state[i], self.scenes[self.episodes[i]["scene"]]
        p = st["pose"]
        h = p.z - sc.ground_level
        dx, dy = float(xy[0]) - p.x, float(xy[1]) - p.y
        front = dx * np.cos(p.yaw) + dy * np.sin(p.yaw)
        left = -dx * np.sin(p.yaw) + dy * np.cos(p.yaw)
        return abs(front) <= h + 1e-6 and abs(left) <= h + 1e-6

    # ---- scoring -------------------------------------------------------------------------------
    def results(self) -> tuple[dict, list[dict]]:
        per = []
        for e, st in zip(self.episodes, self.state):
            gx, gy = e["goal"][0], e["goal"][1]
            start = Pose(*e["start_pose"])
            d0 = float(np.hypot(gx - start.x, gy - start.y))
            if st is None:                            # never run: it stays at its start
                st = {"pose": start, "visited": [start], "path": 0.0, "steps": 0, "final": None,
                      "final_invalid": False, "done": False}
            last = st["pose"]
            fx, fy = last.x, last.y                   # the drone's own final position; `final` is not scored
            ne = float(np.hypot(gx - fx, gy - fy))
            length = st["path"]
            oracle = min([ne] + [float(np.hypot(gx - p.x, gy - p.y)) for p in st["visited"]])
            sr = ne <= SUCCESS_DIST
            per.append({"episode_id": e["episode_id"], "scene": e["scene"], "ne": round(ne, 2),
                        "success": bool(sr), "oracle_success": bool(oracle <= SUCCESS_DIST),
                        "spl": float(sr) * d0 / max(d0, length, 1e-9), "start_to_goal": round(d0, 2),
                        "steps": st["steps"], "stopped": bool(st["done"]), "named_final": st["final"] is not None,
                        "final_outside_view": bool(st["final_invalid"])})
        n = max(len(per), 1)
        summary = {"sr": sum(p["success"] for p in per) / n,
                   "ne": float(np.mean([p["ne"] for p in per])) if per else 0.0,
                   "osr": sum(p["oracle_success"] for p in per) / n,
                   "spl": float(np.mean([p["spl"] for p in per])) if per else 0.0}
        summary["score"] = summary["sr"]
        summary["n_not_run"] = sum(s is None for s in self.state)
        summary["n_not_stopped"] = sum(1 for s in self.state if s is not None and not s["done"])
        summary["n_final_outside_view"] = sum(1 for s in self.state if s is not None and s["final_invalid"])
        by_scene = {}
        for p in per:
            by_scene.setdefault(p["scene"], []).append(p["success"])
        summary["sr_by_scene"] = {k: sum(v) / len(v) for k, v in sorted(by_scene.items())}
        return summary, per


def _point(v) -> bool:
    try:
        return len(v) == 2 and all(np.isfinite(float(c)) for c in v)
    except (TypeError, ValueError):
        return False


def load_scenes(scenes_dir: str | Path, names, load_gsam: bool = True) -> dict[str, Scene]:
    return {n: Scene(Path(scenes_dir) / n, load_gsam) for n in names}
