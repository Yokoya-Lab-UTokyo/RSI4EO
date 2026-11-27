#!/bin/sh
# Submission entry point. The grader calls it exactly once:
#
#     run.sh <input_dir> <output_dir>
#
# and expects <output_dir>/answers.json with an answer for every question of <input_dir>/questions.json.
# One process per GPU answers its share of the questions; answers.json is rewritten every
# minute from what they have so far, so a run that is cut short still has its answers scored.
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
while :; do
    alive=0
    for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
    python3 merge.py "$2" >/dev/null 2>&1 || true
    [ "$alive" = 1 ] || break
    sleep 60
done
wait
python3 merge.py "$2"
