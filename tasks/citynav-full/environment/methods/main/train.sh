#!/bin/sh
# The starter trains nothing (it uses no model); this only checks it on 200 training
# episodes, scored as the self-check scores. Wrap any training of yours in `timeout 4h` too.
set -eu
cd "$(dirname "$0")"
timeout 4h python3 policy.py --train-check 200
