#!/bin/bash
# Entry point: run.sh <input_dir> <output_dir>
# One worker per visible GPU (CUDA_VISIBLE_DEVICES when set, else every GPU on the machine); worker
# r of n takes every n-th pair.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
gpus=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)}
[ -n "$gpus" ] || gpus=0
n=$(echo "$gpus" | tr ',' '\n' | wc -l)
pids=()
rank=0
for g in $(echo "$gpus" | tr ',' ' '); do
    CUDA_VISIBLE_DEVICES=$g python3 predict_advanced.py --input "$1" --output "$2" --rank "$rank" --world "$n" &
    pids+=("$!")
    rank=$((rank + 1))
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
exit "$status"
