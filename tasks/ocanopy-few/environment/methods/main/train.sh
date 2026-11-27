#!/bin/sh
# One training run of the starter, hard-capped at 4 hours.
#   ./train.sh [train.py options]
set -eu
cd "$(dirname "$0")"
exec timeout --signal=TERM --kill-after=60 4h python3 train.py "$@"
