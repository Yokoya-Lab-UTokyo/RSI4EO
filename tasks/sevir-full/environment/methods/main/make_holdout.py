"""Cut a hold-out set laid out like the self-check's from the last training events in time.

    python3 make_holdout.py --last 300 --out /app/holdout

Writes <out>/inputs/<id>.npy (13 frames) and <out>/labels/<id>.npy (the 12 frames after them) for
3 windows of each event (frames 0-24, 12-36 and 24-48, the way the validation and test samples
were cut). Train with `train.py --holdout-last 300` to keep those events out of training; then

    ./run.sh /app/holdout/inputs /tmp/pred && python3 evaluate.py /tmp/pred /app/holdout
"""

import argparse
import os

import numpy as np

from data import N_IN, N_OUT, list_events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/app/data/train")
    ap.add_argument("--last", type=int, default=300)
    ap.add_argument("--out", default="/app/holdout")
    args = ap.parse_args()
    for sub in ("inputs", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    n = 0
    for event in list_events(args.data)[-args.last:]:
        ev = np.load(os.path.join(args.data, "events", f"{event}.npy"), mmap_mode="r")
        for start in (0, 12, 24):
            seg = np.asarray(ev[start:start + N_IN + N_OUT])
            np.save(os.path.join(args.out, "inputs", f"{event}_{start:02d}.npy"), seg[:N_IN])
            np.save(os.path.join(args.out, "labels", f"{event}_{start:02d}.npy"), seg[N_IN:])
            n += 1
    print(f"wrote {n} samples to {args.out}")


if __name__ == "__main__":
    main()
