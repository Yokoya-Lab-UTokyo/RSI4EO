"""Copy the EMA weights a stage saved at one update to their final file name.

train_dino.py keeps EMA weights as <name>_<update>.pt (every --keep-every updates) and
<name>_last.pt (the last update). The copy is made only after the stored update number
and run name have been checked.
"""
import argparse
import os
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage-dir', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--any-step', action='store_true', help='Short test runs: accept the last update.')
    args = ap.parse_args()
    weights = Path(args.stage_dir) / 'weights'
    paths = [weights / f'{args.name}_{args.step}.pt', weights / f'{args.name}_last.pt']
    for path in paths:
        if not path.is_file():
            continue
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        step, name = state.get('step'), state.get('args', {}).get('name')
        del state
        if name != args.name:
            raise SystemExit(f'{path}: run name {name!r}, expected {args.name!r}')
        if step == args.step or args.any_step:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + '.tmp')
            shutil.copyfile(path, temporary)
            os.replace(temporary, output)
            print(f'{path} (update {step}) -> {output}', flush=True)
            return
    raise SystemExit(f'no checkpoint of {args.name} at update {args.step} in {weights}')


if __name__ == '__main__':
    main()
