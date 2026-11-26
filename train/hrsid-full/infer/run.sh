#!/bin/sh
# Entry point: run.sh <input_dir> <output_dir>
# Writes <output_dir>/<image stem>.json for every image in <input_dir>.
# One worker process per GPU listed in CUDA_VISIBLE_DEVICES (every visible GPU
# when it is unset); infer.py uses min(--gpus, torch.cuda.device_count()).
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPUS=$(printf '%s\n' "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
else
  GPUS=64
fi
exec python3 infer.py --input "$1" --output "$2" --settings inference.json --gpus "$GPUS"
