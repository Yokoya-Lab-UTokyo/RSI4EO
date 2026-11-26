#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$2"
# One process per GPU listed in CUDA_VISIBLE_DEVICES; process
# <rank> uses cuda:<rank> of that list and takes every <world>-th input series. Without the
# variable, every GPU torch can see is used.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
    world=${#gpus[@]}
else
    world=$(python3 -c 'import torch; print(max(torch.cuda.device_count(), 1))')
fi
pids=()
for rank in $(seq 0 $((world - 1))); do
    python3 infer.py --input "$1" --output "$2" --rank "$rank" --world "$world" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
