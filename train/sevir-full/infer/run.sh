#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
mkdir -p "$2"
ngpu=$(python3 -c 'import torch; print(torch.cuda.device_count())')
pids=()
for ((rank=0; rank<ngpu; rank++)); do
  python3 predict_prob.py --input "$1" --output "$2" --rank "$rank" --world "$ngpu" --batch 8 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
