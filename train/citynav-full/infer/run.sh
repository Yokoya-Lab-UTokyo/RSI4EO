#!/bin/sh
# Entry point: run.sh <input_dir> <output_dir>
#
# <input_dir> holds episodes.json and scenes.json (what every episode and scene shows publicly)
# and sim.sock, the simulator socket of the episodes to fly. The pipeline flies the episodes
# through it; the simulator records the outcome. <output_dir> is free for logs.
# One policy process per visible GPU (CUDA_VISIBLE_DEVICES when set, else every GPU on the
# machine), each taking batches of episodes until none are left.
set -eu
cd "$(dirname "$0")"
mkdir -p "$2"
gpus=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)}
[ -n "$gpus" ] || gpus=0
pids=""
i=0
for g in $(echo "$gpus" | tr ',' ' '); do
    CUDA_VISIBLE_DEVICES=$g python3 visual_policy.py --visual artifacts/visual_masked_all.pt --vlm artifacts/vlm8_clean_all_epoch2 --vlm2 artifacts/mdn_highres_all500 --ensemble-density --route-vehicles --vlm-strength 2 --rgb-size 1000 --vlm-pixels 1280 --input "$1" > "$2/policy_$i.log" 2>&1 &
    pids="$pids $!"
    i=$((i + 1))
done
status=0
for pid in $pids; do
    wait "$pid" || status=1
done
tail -n 5 "$2"/policy_*.log
exit $status
