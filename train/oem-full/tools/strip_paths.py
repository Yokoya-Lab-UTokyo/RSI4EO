"""Store the file paths recorded in checkpoints relative to the scratch directory.

Training arguments saved with a checkpoint include the paths of the checkpoints it started
from (for example --resume). This rewrites every string that starts with the given prefix
to the part after it; tensors are left untouched.

python3 strip_paths.py --prefix "$WORK/" file.pt [file.pt ...]
"""
import argparse
import os
from collections import OrderedDict
from pathlib import Path

import torch


def strip(value, prefix):
    if isinstance(value, str):
        return value[len(prefix):] if value.startswith(prefix) else value
    if isinstance(value, OrderedDict):
        return OrderedDict((k, strip(v, prefix)) for k, v in value.items())
    if isinstance(value, dict):
        return {k: strip(v, prefix) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(strip(v, prefix) for v in value)
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True)
    ap.add_argument('files', nargs='+')
    args = ap.parse_args()
    for name in args.files:
        path = Path(name)
        state = torch.load(path, map_location='cpu', weights_only=False)
        cleaned = strip(state, args.prefix)
        temporary = path.with_name(path.name + '.tmp')
        torch.save(cleaned, temporary)
        os.replace(temporary, path)
        print(f'{path}: paths under {args.prefix} stored relative to it', flush=True)


if __name__ == '__main__':
    main()
