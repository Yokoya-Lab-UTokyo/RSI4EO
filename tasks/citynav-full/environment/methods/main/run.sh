#!/bin/sh
# Submission entry point. The grader calls it exactly once:
#
#     run.sh <input_dir> <output_dir>
#
# <input_dir> holds episodes.json and scenes.json (what every episode and scene shows publicly)
# and sim.sock, the simulator of the hidden episodes. The pipeline flies the episodes through
# it; the score is whatever the simulator recorded. <output_dir> is free for logs.
# One policy process per GPU, each taking batches of episodes until none are left.
set -eu
cd "$(dirname "$0")"
mkdir -p "$2"
n=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$n" -ge 1 ] || n=1
pids=""
for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=$i python3 policy.py --input "$1" > "$2/policy_$i.log" 2>&1 &
    pids="$pids $!"
done
status=0
for pid in $pids; do
    wait "$pid" || status=1
done
tail -n 5 "$2"/policy_*.log
exit $status
