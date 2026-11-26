"""Watch a running training process and act at a given step.

usage:
  watch.py keep-ema DIR STEP TARGET --pid PID
      Wait until DIR/ema.pth holds iteration STEP, save it as DIR/TARGET, then
      stop the process group of PID.
  watch.py stop-at LOG STEP --pid PID
      Stop the process group of PID once LOG (JSON lines) reports step >= STEP.

Exit codes: 0 = done and process stopped; 3 = process ended before the step was
reached; 1 = the step was skipped (e.g. EMA already past STEP).
"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().split(')')[-1].split()[0] != 'Z'
    except OSError:
        return False


def stop(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(120):
        if not alive(pid):
            return
        time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def keep_ema(args):
    import torch
    directory = Path(args.path)
    source, target = directory / 'ema.pth', directory / args.target
    seen = None
    while True:
        ended = not alive(args.pid)
        try:
            stamp = source.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if stamp is not None and stamp != seen:
            if not ended:
                time.sleep(5)
            try:
                state = torch.load(source, map_location='cpu', weights_only=False)
            except Exception:
                if ended:
                    return 3
                time.sleep(5)
                continue
            seen = stamp
            iteration = int(state['iteration'])
            if iteration == args.step:
                temporary = target.with_suffix('.tmp')
                torch.save(state, temporary)
                os.replace(temporary, target)
                print(f'kept {target} at iteration {iteration}', flush=True)
                stop(args.pid)
                return 0
            if iteration > args.step:
                print(f'EMA already at {iteration}, past {args.step}', flush=True)
                stop(args.pid)
                return 1
            del state
        if ended:
            return 3
        time.sleep(10)


def stop_at(args):
    log = Path(args.path)
    while True:
        if not alive(args.pid):
            return 3
        if log.exists():
            last = 0
            for line in log.read_text().splitlines():
                try:
                    last = max(last, int(json.loads(line).get('step', 0)))
                except Exception:
                    pass
            if last >= args.step:
                print(f'{log} reached step {last}; stopping', flush=True)
                stop(args.pid)
                return 0
        time.sleep(10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['keep-ema', 'stop-at'])
    p.add_argument('path')
    p.add_argument('step', type=int)
    p.add_argument('target', nargs='?', default='')
    p.add_argument('--pid', type=int, required=True)
    args = p.parse_args()
    sys.exit(keep_ema(args) if args.mode == 'keep-ema' else stop_at(args))


if __name__ == '__main__':
    main()
