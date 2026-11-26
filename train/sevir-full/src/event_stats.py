"""Per-event exceedance frequencies at the six VIL thresholds (used for intensity-weighted sampling).

    python3 event_stats.py --data /app/data/train --out event_stats.json
"""
import argparse, csv, json, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np


def calc(r, data):
    a = np.load(f'{data}/events/' + r['event'] + '.npy', mmap_mode='r')[::6, ::4, ::4]
    f = [float((a >= t).mean()) for t in [16, 74, 133, 160, 181, 219]]
    return r['event'], f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/app/data/train')
    ap.add_argument('--out', default='event_stats.json')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(f'{a.data}/events.csv')))
    t = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        stats = dict(ex.map(partial(calc, data=a.data), rows, chunksize=32))
    json.dump(stats, open(a.out, 'w'))
    print('events', len(stats), 'seconds', round(time.time() - t, 1))


if __name__ == '__main__':
    main()
