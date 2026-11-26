#!/bin/sh
# Inference entry point:
#
#     run.sh <input_dir> <output_dir>
#
# writes <output_dir>/<tile stem>.png for every tile in <input_dir>.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export PROJ_NETWORK=OFF
export TOKENIZERS_PARALLELISM=false
if [ -f inference.json ]; then
    exec python3 infer_dino.py --input "$1" --output "$2" --config inference.json
fi
exec python3 predict.py --input "$1" --output "$2" --weights weights/starter.pt
