#!/bin/sh
# Submission entry point. The grader calls it exactly once:
#
#     run.sh <input_dir> <output_dir>
#
# and expects <output_dir>/<id>.tif for every pair <input_dir>/left/<id>.tif.
set -eu
cd "$(dirname "$0")"
exec python3 predict.py --input "$1" --output "$2" --weights weights/starter.pt
