"""Fixed local holdout: one random complete day per month (8-35 events that day), seed 1729.

    python3 make_split.py --data /app/data/train --out split.json
"""
import argparse, collections, csv, json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/app/data/train')
    ap.add_argument('--out', default='split.json')
    a = ap.parse_args()
    r = list(csv.DictReader(open(f'{a.data}/events.csv')))
    days = collections.defaultdict(list)
    for x in r:
        days[x['start_utc'][:10]].append(x)
    rng = np.random.default_rng(1729)
    held = []
    for month in sorted(set(x['start_utc'][:7] for x in r)):
        ds = [d for d, rows in days.items() if d[:7] == month and 8 <= len(rows) <= 35]
        if ds:
            held.append(str(rng.choice(ds)))
    val = [x['event'] for x in r if x['start_utc'][:10] in held]
    train = [x['event'] for x in r if x['start_utc'][:10] not in held]
    obj = {'seed': 1729, 'heldout_days': held, 'train': train, 'val': val,
           'val_summer': [x['event'] for x in r if x['event'] in val and x['start_utc'][5:7] in ['06', '07', '08', '09', '10', '11']]}
    json.dump(obj, open(a.out, 'w'), indent=2)
    print('split', len(train), len(val), len(obj['val_summer']), held)


if __name__ == '__main__':
    main()
