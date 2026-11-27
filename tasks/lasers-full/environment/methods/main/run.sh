#!/bin/sh
# Submission entry point. The grader calls it exactly once:
#
#     run.sh <input_dir> <output_dir>
#
# and expects <output_dir>/<query id>_<k>.png (k = 1, 2, ...) for every query of <input_dir>/queries.json.
# One process per GPU does its share of the queries.
set -eu
cd "$(dirname "$0")"
mkdir -p "$2"
n=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$n" -ge 1 ] || n=1      # no nvidia-smi: one process on whatever device there is
pids=""
for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=$i python3 predict.py --input "$1" --output "$2" --shards "$n" --shard "$i" &
    pids="$pids $!"
done
# Wait for every process; the masks of the others are kept, but a failed one makes the run fail.
status=0
for pid in $pids; do
    wait "$pid" || status=1
done
exit $status
