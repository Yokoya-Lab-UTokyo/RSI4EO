"""CityNav scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Language-goal aerial navigation, run closed-loop: while the submitted pipeline runs, the
simulator of the sealed set (the scenes' rasters and the episodes' targets, root-only) serves
it over a Unix socket in <input_dir>/sim.sock; the pipeline steps every episode through it.
The score is the success rate: the share of episodes in which the drone ends within 20 m of
the target (its own final position, in the ground plane), as GeoNav and ViSA score CityNav. The simulator itself is /opt/citynav/citynav
(env.py has the protocol and the metrics).

grade.py calls open_simulation() before running the pipeline and closes it afterwards;
score() then reads the episodes' outcomes. Episodes the pipeline never ran end at their start.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/opt/citynav")
from citynav.env import Navigator, load_scenes  # noqa: E402
from citynav.server import SimServer  # noqa: E402

METRIC_NAME = "SR"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0
INPUT_SUBDIR = "inputs"
NOT_SHOWN = ("per_episode",)
VALIDATION_DIR = "/srv/val"

_last: Navigator | None = None


def _navigator(heldout_dir: str) -> Navigator:
    lab = Path(heldout_dir) / "labels"
    episodes = json.loads((lab / "episodes.json").read_text())
    scene_info = json.loads((lab / "scenes.json").read_text())
    names = sorted({e["scene"] for e in episodes})
    return Navigator(episodes, load_scenes(lab / "scenes", names), {n: scene_info[n] for n in names})


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: the same episodes in inputs and labels, every scene there."""
    lab, inp = Path(heldout_dir) / "labels", Path(heldout_dir) / INPUT_SUBDIR
    full = json.loads((lab / "episodes.json").read_text())
    public = json.loads((inp / "episodes.json").read_text())
    scenes = {e["scene"] for e in full}
    if not full or [e["episode_id"] for e in full] != [e["episode_id"] for e in public] \
            or any(not (lab / "scenes" / s / "rgb.png").is_file() for s in scenes) \
            or any("goal" in e for e in public):
        raise RuntimeError(f"held-out episodes and scenes do not match: {len(public)} public, {len(full)} sealed")
    return len(full)


class _Simulation:
    """The simulator of one sealed set, served for one pipeline run."""

    def __init__(self, heldout_dir: str, scratch: Path):
        global _last
        self.nav = _last = _navigator(heldout_dir)
        self.input_dir = Path(scratch) / "sim_inputs"
        self.input_dir.mkdir(mode=0o755)
        for name in ("episodes.json", "scenes.json"):
            shutil.copyfile(Path(heldout_dir) / INPUT_SUBDIR / name, self.input_dir / name)
            os.chmod(self.input_dir / name, 0o644)
        self.server = SimServer(self.nav, str(self.input_dir / "sim.sock")).start()

    def close(self) -> None:
        self.server.close()


def open_simulation(heldout_dir: str, scratch: Path) -> _Simulation:
    return _Simulation(heldout_dir, scratch)


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score the episodes as the last simulation of this set left them (none run: all at their start).

    The pipeline's output directory is not read. Returns (summary, problems); a problem names an
    episode the pipeline never ran or never stopped.
    """
    global _last
    nav = _last if _last is not None else _navigator(heldout_dir)
    _last = None
    summary, per = nav.results()
    problems = [f"{p['episode_id']}: never run" for p, s in zip(per, nav.state) if s is None]
    problems += [f"{p['episode_id']}: did not stop (scored where it was)" for p, s in zip(per, nav.state)
                 if s is not None and not s["done"]]
    if os.path.realpath(heldout_dir) != VALIDATION_DIR:
        summary["per_episode"] = per
    summary["n_items"] = len(per)
    summary["n_unscorable"] = summary["n_not_run"]
    return summary, problems
