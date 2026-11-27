#!/bin/sh
# Submission entry point. The grader calls it exactly once:
#
#     run.sh <input_dir> <output_dir>
#
# where <input_dir> holds pre/<name>.tif and post/<name>.tif for every pair, and expects
# <output_dir>/<name>.png for every pair.
set -eu
cd "$(dirname "$0")"
exec python3 predict.py --input "$1" --output "$2" --weights weights/starter.pt
