#!/bin/bash
# Open-Canopy (full labels): train the four networks of the final ensemble on one GPU,
# then assemble the inference pipeline in $OUT/main.
#
#   stage 1  dinov3_r50         DINOv3-SAT ViT-L/16 (RGB+NIR patch embed) + ResNet-50, full-res head   (seed 73)
#   stage 2  dinov3_r50_hr      stage 1 best -> native 640 crops, float32 output head                  (seed 73)
#   stage 3  dinov2_r18        DINOv2 ViT-L/14 (RGB+NIR) + ResNet-18, pixel refiner                   (seed 117)
#   stage 4  dinov2_r18_hr  stage 3 best -> native 672 crops                                       (seed 117)
#
# Environment: OUT (output root), WORK (scratch), SMOKE_TEST=1 for a short end-to-end test.
# Optional argument: a stage group, so the two independent chains can run as separate
# single-GPU jobs sharing one WORK:  dinov3 (stages 1-2) | dinov2 (stages 3-4) | assemble | all (default).
set -euo pipefail
RECIPE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:?set OUT}"
WORK="${WORK:?set WORK}"
SMOKE="${SMOKE_TEST:-0}"
GROUP="${1:-all}"
case "$GROUP" in all|dinov3|dinov2|assemble) ;; *) echo "unknown group $GROUP"; exit 2;; esac
want() { [ "$GROUP" = all ] || [ "$GROUP" = "$1" ]; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTHONPATH="$RECIPE/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK" "$OUT"
cd "$WORK"

# Flags shared by all four training runs.
COMMON=(--world 4 --val-every 2000 --val-batch 8 --nval 768 --no-scale --compile --deterministic)
if [ "$SMOKE" = "1" ]; then
    # Quick end-to-end test: few steps, a small holdout, fewer loader workers.
    SMOKE_FLAGS=(--val-every 60 --holdout-limit 16)
    steps() { echo 60; }
    WORKERS=4
else
    SMOKE_FLAGS=()
    steps() { echo "$1"; }
    WORKERS=""
fi
workers() { if [ -n "$WORKERS" ]; then echo "$WORKERS"; else echo "$1"; fi; }

run_stage() {  # name, then train_canopy.py arguments
    local name="$1"; shift
    if [ -f "weights/${name}.done" ]; then
        echo "[train.sh] $name already finished, skipping"; return
    fi
    echo "[train.sh] $(date -u +%FT%TZ) start $name"
    python3 "$RECIPE/src/train_canopy.py" --name "$name" "$@" "${COMMON[@]}" "${SMOKE_FLAGS[@]}" --out-dir "$WORK" \
        2>&1 | tee "logs_${name}.console.log"
    touch "weights/${name}.done"
    echo "[train.sh] $(date -u +%FT%TZ) end $name"
}
mkdir -p weights

if want dinov3; then
run_stage dinov3_r50 --arch dino_r50_nir --steps "$(steps 40000)" --crop 448 --batch 32 --workers "$(workers 16)" \
    --lr 0.0006 --encoder-lr 0.00006 --cnn-lr 0.0003 --warmup 750 --val-crop 640 --seed 73

run_stage dinov3_r50_hr --arch dino_r50_nir_fp32 --initialize-from weights/dinov3_r50_best.pt \
    --steps "$(steps 14000)" --crop 640 --batch 16 --workers "$(workers 12)" \
    --lr 0.00018 --encoder-lr 0.000008 --cnn-lr 0.00006 --warmup 500 --val-crop 672 --seed 73
fi

if want dinov2; then
run_stage dinov2_r18 --arch dinov2_r18_refine --steps "$(steps 40000)" --crop 560 --batch 16 --workers "$(workers 12)" \
    --lr 0.0004 --encoder-lr 0.00003 --cnn-lr 0.00015 --warmup 750 --val-crop 672 --seed 117

run_stage dinov2_r18_hr --arch dinov2_r18_refine --initialize-from weights/dinov2_r18_best.pt \
    --steps "$(steps 14000)" --crop 672 --batch 16 --workers "$(workers 12)" \
    --lr 0.00012 --encoder-lr 0.000006 --cnn-lr 0.00004 --warmup 500 --val-crop 672 --seed 117
fi

want assemble || exit 0
for run in dinov3_r50_hr dinov2_r18 dinov2_r18_hr; do
    [ -f "weights/$run.done" ] || { echo "[train.sh] $run has not finished"; exit 1; }
done

# Assemble the inference pipeline: code and ensemble configuration are fixed; the
# checkpoints are the holdout-best weights of stages 2, 3 and 4.
MAIN="$OUT/main"
rm -rf "$MAIN.tmp"
mkdir -p "$MAIN.tmp/weights" "$MAIN.tmp/configs"
cp "$RECIPE"/infer/{run.sh,infer.py,canopy_model.py,dataset.py,predict_ops.py} "$MAIN.tmp/"
cp "$RECIPE/infer/configs/inference.json" "$MAIN.tmp/configs/"
cp weights/dinov3_r50_hr_best.pt "$MAIN.tmp/weights/dinov3_r50_hr.pt"
cp weights/dinov2_r18_best.pt "$MAIN.tmp/weights/dinov2_r18.pt"
cp weights/dinov2_r18_hr_best.pt "$MAIN.tmp/weights/dinov2_r18_hr.pt"
chmod +x "$MAIN.tmp/run.sh"
rm -rf "$MAIN"
mv "$MAIN.tmp" "$MAIN"
sha256sum "$MAIN"/weights/*.pt
echo "[train.sh] $(date -u +%FT%TZ) pipeline ready in $MAIN"
