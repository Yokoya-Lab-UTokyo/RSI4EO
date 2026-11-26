#!/bin/sh
# Entry point:
#
#     run.sh <input_dir> <output_dir>
#
# writes <output_dir>/answers.json with an answer for every question of <input_dir>/questions.json.
# The questions are split into a fixed number of shards (4, by image-name hash), so every shard sees
# the same batches whatever the number of GPUs. Shards are spread over the GPUs in
# CUDA_VISIBLE_DEVICES (or all GPUs listed by nvidia-smi when it is unset); a GPU with several shards
# answers them one after another. answers.json is rewritten every ten seconds from what the
# processes have so far, so a run that is cut short still has its answers.
set -eu
cd "$(dirname "$0")"
mkdir -p "$2"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
SHARDS=4
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    devices=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')
else
    n=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "$n" -ge 1 ] || n=1      # no nvidia-smi: one process on whatever device there is
    devices=$(seq 0 $((n - 1)))
fi
ndev=$(echo $devices | wc -w)
pids=""
k=0
for d in $devices; do
    (
        i=$k
        while [ "$i" -lt "$SHARDS" ]; do
            CUDA_VISIBLE_DEVICES=$d python3 predict.py --input "$1" --output "$2" --shards "$SHARDS" --shard "$i" || exit 1
            i=$((i + ndev))
        done
    ) &
    pids="$pids $!"
    k=$((k + 1))
done
while :; do
    alive=0
    for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
    python3 merge.py "$2" >/dev/null 2>&1 || true
    [ "$alive" = 1 ] || break
    sleep 10
done
wait
python3 merge.py "$2"
