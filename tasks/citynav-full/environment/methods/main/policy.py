"""The starter policy: fly to the landmark the description names and answer its centre.

For each episode:
1. find the landmark the description mentions among the scene's named landmarks (closest name)
   and fly towards the centre of its outline (the start position if there is none);
2. once there (or when moves run out), stop and name that centre as the target, if it is in view.

No model is used and nothing is trained: it is a plain map baseline.

    python3 policy.py --input <dir with sim.sock>          # what run.sh does
    python3 policy.py --train-check 200                      # the same on 200 training episodes, scored
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys

import numpy as np

sys.path.insert(0, "/opt/citynav")

ARRIVED = 25.0     # metres from the landmark centre at which the drone stops
IN_VIEW = 45.0     # the centre is named as the answer only within this distance (the view is 100 m x 100 m)


def landmark_centre(episode: dict, scenes: dict) -> tuple[float, float]:
    lms = scenes[episode["scene"]]["landmarks"]
    names = [lm["name"] for lm in lms]
    for wanted in episode["landmarks"]:
        best = max(names, key=lambda n: difflib.SequenceMatcher(None, n.lower(), wanted.lower()).ratio(), default=None)
        if best is not None:
            c = np.asarray(lms[names.index(best)]["contour"], float)
            return float(c[:, 0].mean()), float(c[:, 1].mean())
    return float(episode["start_pose"][0]), float(episode["start_pose"][1])


def run(env) -> None:
    info = env.info()
    scenes, max_steps = info["scenes"], info["max_steps"]
    n = 0
    while (batch := env.next_batch(rgb_size=8)) is not None:
        goals = [landmark_centre(e, scenes) for e in batch.episodes]
        while batch.active:
            poses = batch.obs["pose"]
            actions = []
            for k, i in enumerate(batch.active):
                x, y = poses[k][0], poses[k][1]
                gx, gy = goals[i]
                dist = float(np.hypot(gx - x, gy - y))
                if dist <= ARRIVED or batch.obs["step"][k] >= max_steps:
                    actions.append({"stop": True, "final": [gx, gy]} if dist <= IN_VIEW else {"stop": True})
                else:
                    actions.append({"goal": [gx, gy]})
            batch.step(actions)
        n += len(batch.episodes)
        print(f"{n} episodes done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="the directory run.sh was given (holds sim.sock)")
    ap.add_argument("--train-check", type=int, default=0, help="run on the first N training episodes and print the scores")
    a = ap.parse_args()
    if a.train_check:
        from citynav.local import LocalEnv
        env = LocalEnv("/app/data/train", limit=a.train_check, load_gsam=False)
        run(env)
        summary, _ = env.results()
        print(json.dumps(summary, indent=2))
    else:
        from citynav.client import connect
        run(connect(a.input))


if __name__ == "__main__":
    main()
