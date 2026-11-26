#!/bin/bash
# LRS-GRO uses the frozen Qwen3-VL-8B-Instruct checkpoint (/opt/checkpoints/hf/Qwen3-VL-8B-Instruct)
# without any training, so this script only assembles the inference pipeline in $OUT/main.
# Training questions and answers under /app/data/train are read at inference time as text
# examples in the prompt.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
OUT=${OUT:?set OUT to the output directory}
test -d /opt/checkpoints/hf/Qwen3-VL-8B-Instruct
test -f /app/data/train/questions.json && test -f /app/data/train/answers.json
rm -rf "$OUT/main"
mkdir -p "$OUT/main"
cp -a "$RECIPE/infer/." "$OUT/main/"
chmod +x "$OUT/main/run.sh"
echo "assembled $OUT/main:"; ls -la "$OUT/main"
