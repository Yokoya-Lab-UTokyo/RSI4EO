#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$2"
# One process per visible GPU; each takes every n-th tile.
ngpu=$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')
pids=()
for rank in $(seq 0 $((ngpu - 1))); do
    python3 infer.py --input "$1" --output "$2" --rank "$rank" --world "$ngpu" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
