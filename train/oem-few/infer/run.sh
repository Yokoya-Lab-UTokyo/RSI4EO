#!/bin/bash
# Entry point: run.sh <input_dir> <output_dir>
# Writes one class-index PNG per GeoTIFF in <input_dir>. One worker per visible GPU
# (CUDA_VISIBLE_DEVICES when set, else every GPU on the machine); the workers share the tiles
# through claim files in <output_dir>/.claims.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "$2"
gpus=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)}
[ -n "$gpus" ] || gpus=0
n=$(echo "$gpus" | tr ',' '\n' | wc -l)
pids=()
i=0
for g in $(echo "$gpus" | tr ',' ' '); do
    CUDA_VISIBLE_DEVICES=$g python3 infer.py --input "$1" --output "$2" --shard "$i" --shards "$n" --dynamic &
    pids+=($!)
    i=$((i + 1))
done
result=0
for pid in "${pids[@]}"; do
    wait "$pid" || result=1
done
rmdir "$2/.claims" 2>/dev/null || true
exit "$result"
