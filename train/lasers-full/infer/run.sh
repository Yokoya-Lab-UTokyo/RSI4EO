#!/bin/bash
# Entry point: run.sh <input_dir> <output_dir>
# The queries are split into 4 fixed interleaved shards
# (predict_trained.py --shards 4 --shard i takes rows[i::4] and batches them by 4), so every
# batch holds the same queries. The shards run one after another on the visible GPU; when
# CUDA_VISIBLE_DEVICES lists several GPUs, they are spread over those GPUs.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/lasers-kernels-${UID}"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$2"
shards=4
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0}"
[ "${#devices[@]}" -gt 0 ] || devices=(0)
n=${#devices[@]}
status=0
for ((first=0; first<shards; first+=n)); do
 pids=()
 for ((j=0; j<n && first+j<shards; j++)); do
  CUDA_VISIBLE_DEVICES=${devices[$j]} python3 predict_trained.py --input "$1" --output "$2" --shards "$shards" --shard "$((first+j))" &
  pids+=("$!")
 done
 for pid in "${pids[@]}"; do wait "$pid" || status=1; done
done
exit "$status"
