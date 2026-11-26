#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export GDAL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$2"
ngpu=$(python3 -c 'import torch; print(max(1,torch.cuda.device_count()))')
pids=()
for ((rank=0; rank<ngpu; rank++)); do
  python3 infer_canopy.py --input "$1" --output "$2" --rank "$rank" --world "$ngpu" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
