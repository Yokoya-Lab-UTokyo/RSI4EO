#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$2"
# One process per visible GPU (CUDA_VISIBLE_DEVICES when set, else every GPU on the machine).
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
world=${#gpus[@]}
[ "$world" -ge 1 ] || { gpus=(0); world=1; }
pids=()
for rank in $(seq 0 $((world - 1))); do
    CUDA_VISIBLE_DEVICES="${gpus[$rank]}" python3 infer_temporal.py --input "$1" --output "$2" --rank "$rank" --world "$world" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
