#!/bin/bash
# HRSID ship instance segmentation: train the full pipeline on one GPU, from the
# training annotations and the ImageNet / DINOv2 / DINOv3-SAT base weights.
#
#   OUT=/path/to/out bash train.sh [GROUP]   # full training, pipeline in $OUT/main
#   SMOKE_TEST=1 OUT=smoke-out bash train.sh  # a few steps per stage, checks the chain
#
# GROUP (default all = every stage in order) lets independent parts run as separate
# single-GPU jobs that share one WORK; the result is the same as a serial run.
#   base      prep, r101_base, r50_split, hard_train_raw, r50_full
#   refine    mask refiners and pixel corrector                        (after base)
#   sat       sat_detector_fixed, sat_micro_full                        (after base)
#   dinov2    dinov2_detector_full, dinov2_tiled_full                   (after base)
#   r50       r50_tiled_full, r50_micro_full, grown_r101_full, r101_full (after base)
#   assemble  build $OUT/main                          (after refine, sat, dinov2, r50)
# Every stage first checks that the stages it reads from (configs/stage_deps.tsv) are done.
#
# Environment:
#   OUT    where main/ (inference code + weights) is assembled. Default $WORK/out.
#   WORK   intermediate files (weights of every stage, logs, per-stage code).
#          Default ../../work/hrsid-full/{run,smoke} next to this recipe.
#   CUDNN_DETERMINISTIC=1 (default) pins cudnn.deterministic / no benchmark.
# Expects the training data at /app/data/train, base weights under
# /opt/checkpoints and detectron2 sources under /opt/reference/detectron2.
# The script is resumable: finished stages leave a marker in $WORK/done and are skipped.
set -euo pipefail

RECIPE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GROUP="${1:-all}"
case "$GROUP" in all|base|refine|sat|dinov2|r50|assemble) ;; *) echo "unknown group $GROUP" >&2; exit 2;; esac
want() { [ "$GROUP" = all ] || [ "$GROUP" = "$1" ]; }
SMOKE="${SMOKE_TEST:-0}"
DRYRUN="${DRY_RUN:-0}"
if [ "$SMOKE" = 1 ]; then MODE=smoke; else MODE=run; fi
WORK="${WORK:-$RECIPE/../../work/hrsid-full/$MODE}"
OUT="${OUT:-$WORK/out}"
mkdir -p "$WORK" "$OUT"
WORK="$(cd "$WORK" && pwd)"; OUT="$(cd "$OUT" && pwd)"
M="$WORK/main"
mkdir -p "$M/weights" "$M/splits" "$M/configs" "$M/logs" "$WORK/code" "$WORK/done"
cd "$M"

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTHONHASHSEED=0 TRAIN_SEED=20261124
export CUDNN_DETERMINISTIC="${CUDNN_DETERMINISTIC:-1}"
PY=python3
CKPT=/opt/checkpoints/torch/hub/checkpoints
D2REF=/opt/reference/detectron2
R101_YAML_SHA256=9f3971203fe576c132170fad1ab3f0a645d4ff9629eb051bb72ae5c6cecb199a

# Detectors stop on step count only (their learning rate depends on the step
# alone); the time limit is disabled.
D2_ARGS=(--max-seconds 1000000000)
REF_ARGS=()
PIX_ARGS=()
PRED_ARGS=()
if [ "$SMOKE" = 1 ]; then
  D2_ARGS+=(--iters 40 --save-every 10)
  REF_ARGS=(--iters 100 --save-every 50)
  PIX_ARGS=(--iters 20)
  PRED_ARGS=(--limit 16)
  R50_MODEL_STEP=20; R50_EMA_STEP=40; SAT_MICRO_EMA_STEP=40; R50_DETAIL_STOP=1000000000
else
  R50_MODEL_STEP=2000; R50_EMA_STEP=3000; SAT_MICRO_EMA_STEP=4000; R50_DETAIL_STOP=4900
fi

log() { echo "[$(date -u +%FT%TZ)] $*"; }

# codedir STAGE: copy the module versions listed in configs/stage_code.tsv into
# $WORK/code/STAGE as <module>.py; prints the directory.
codedir() {
  local d="$WORK/code/$1" spec mod rev
  rm -rf "$d"; mkdir -p "$d"
  spec=$(awk -F'\t' -v s="$1" '$1==s {print $2}' "$RECIPE/configs/stage_code.tsv")
  [ -n "$spec" ] || { echo "no code versions for stage $1" >&2; exit 1; }
  for item in $spec; do
    mod=${item%%=*}; rev=${item#*=}
    cp "$RECIPE/code_versions/$mod/$rev.py" "$d/$mod.py"
  done
  echo "$d"
}

# seeded SCRIPT ARGS...: run a training script under the seeding wrapper.
seeded() {
  if [ "$DRYRUN" = 1 ]; then echo "RUN $*"; return 0; fi
  $PY "$RECIPE/tools/run_seeded.py" "$@"
}

# stage NAME CMD...: run CMD once, log to logs/NAME.log, leave a marker.
stage() {
  local name=$1; shift
  if [ -f "$WORK/done/$name" ]; then log "skip $name (done)"; return 0; fi
  local dep
  for dep in $(awk -F'\t' -v s="$name" '$1==s {print $2}' "$RECIPE/configs/stage_deps.tsv"); do
    [ "$DRYRUN" = 1 ] || [ -f "$WORK/done/$dep" ] || { log "cannot run $name: $dep is not done"; exit 1; }
  done
  log "start $name"
  local t0=$SECONDS
  if [ "$DRYRUN" = 1 ]; then "$@"; return 0; fi
  if ! "$@" > "logs/$name.log" 2>&1; then
    log "FAILED $name; last lines of logs/$name.log:"; tail -n 30 "logs/$name.log"; exit 1
  fi
  touch "$WORK/done/$name"
  log "done $name in $((SECONDS - t0)) s"
}

# Detector stage (train_d2.py of the version listed in configs/stage_code.tsv).
d2() {
  local name=$1; shift
  local code; code=$(codedir "$name")
  rm -rf "weights/$name"
  seeded "$code/train_d2.py" --name "$name" "$@" "${D2_ARGS[@]}"
}

# Mask refiner stage (train_refiner.py of the version listed in configs/stage_code.tsv).
refiner() {
  local name=$1; shift
  local code; code=$(codedir "$name")
  rm -rf "weights/$name"
  seeded "$code/train_refiner.py" --name "$name" "$@" "${REF_ARGS[@]}"
}

# Pixel corrector stage.
pixel() {
  local name=$1; shift
  local code; code=$(codedir "$name")
  rm -rf "weights/$name"
  seeded "$code/train_pixel_refiner.py" --name "$name" "$@" "${PIX_ARGS[@]}"
}

# watched KIND PATH STEP TARGET -- TRAIN_FUNCTION ARGS...
# Runs a training stage in its own process group and lets tools/watch.py keep a
# checkpoint at a given step and stop the run there.
watched() {
  local kind=$1 path=$2 step=$3 target=$4; shift 5
  if [ "$DRYRUN" = 1 ]; then echo "WATCH $kind $path $step $target"; "$@"; return 0; fi
  # job control puts the background run in its own process group (pgid = pid)
  set -m
  "$@" &
  local pid=$! rc=0 wrc=0
  set +m
  $PY "$RECIPE/tools/watch.py" "$kind" "$path" "$step" $target --pid "$pid" || wrc=$?
  wait "$pid" || rc=$?
  if [ "$wrc" = 0 ]; then return 0; fi
  if [ "$wrc" = 3 ] && [ "$rc" = 0 ] && [ "$SMOKE" = 1 ] && [ "$kind" = stop-at ]; then return 0; fi
  echo "watch $kind $path $step: watcher exit $wrc, training exit $rc" >&2
  return 1
}

# ================================================================ group base
prep() {
  if [ "$DRYRUN" = 1 ]; then echo "RUN prep"; return 0; fi
  $PY "$D2REF/tools/convert-torchvision-to-d2.py" "$CKPT/resnet50-11ad3fa6.pth" weights/r50_imagenet.pkl
  $PY "$RECIPE/tools/make_splits.py" /app/data/train/annotations.json splits
}

r101_base() {
  local code; code=$(codedir r101_config)
  cp "$RECIPE/tools/make_r101_config.py" "$code/"
  seeded "$code/make_r101_config.py"
  if [ "$DRYRUN" = 1 ]; then return 0; fi
  local got; got=$(sha256sum configs/r101_strong.yaml | cut -d' ' -f1)
  echo "configs/r101_strong.yaml sha256 $got (expected: $R101_YAML_SHA256)"
  [ "$got" = "$R101_YAML_SHA256" ] || echo "WARNING: r101_strong.yaml differs from the expected file" >&2
  $PY "$D2REF/tools/convert-torchvision-to-d2.py" "$CKPT/resnet101-cd907fc2.pth" weights/r101_imagenet.pkl
}

# ResNet-50 Cascade Mask R-CNN on the train scenes. Its step-2000 weights give
# the hard examples for the refiner, its step-3000 EMA initialises r50_full.
# The schedule is defined over 10000 steps; training stops after step 3000.
r50_split() {
  watched keep-ema weights/r50_split "$R50_EMA_STEP" ema_003000.pth -- \
    d2 r50_split --iters 10000 --batch 32 --lr 0.0004 --save-every 1000 --ema 0.9995
  if [ "$SMOKE" = 1 ] && [ "$DRYRUN" != 1 ]; then
    cp "weights/r50_split/model_$(printf %06d "$R50_MODEL_STEP").pth" weights/r50_split/model_002000.pth
  fi
}

hard_train_raw() {
  local code; code=$(codedir hard_train_raw)
  rm -rf "$WORK/hard_train_raw" "$WORK/hard_train_pred"
  seeded "$code/predict_d2.py" --input /app/data/train/images --output "$WORK/hard_train_pred" \
    --weights weights/r50_split/model_002000.pth --config weights/r50_split/config.yaml \
    --annotations splits/train.json --gpus 1 --batch 6 --raw "$WORK/hard_train_raw" --raw-only "${PRED_ARGS[@]}"
}

if want base; then
stage prep prep
stage r101_base r101_base
stage r50_split r50_split
stage hard_train_raw hard_train_raw
stage r50_full d2 r50_full --split full --init weights/r50_split/ema_003000.pth --iters 6000 --batch 24 \
  --lr 0.00015 --backbone-lr 0.5 --save-every 500 --ema 0.9995 --sizes 896,1024,1152 --seed 124
fi

# ================================================================ group refine
if want refine; then
stage refiner_split refiner refiner_split --iters 6000 --batch 96
stage refiner_aligned refiner refiner_aligned --iters 6000 --batch 96 --init weights/refiner_split/best.pth \
  --lr 0.0002 --label-shift 0.5 --seed 321
# Runs to step 4900 and stops (holdout checks at 1000..4000; best.pth is the best of these).
stage refiner_r50_detail watched stop-at weights/refiner_r50_detail/train.jsonl "$R50_DETAIL_STOP" "" -- \
  refiner refiner_r50_detail --iters 8000 --batch 64 --encoder resnet50 --detail --size 256 --lr 0.0004 \
  --label-shift 0.5 --hard-raw "$WORK/hard_train_raw" --hard-fraction 0.25 --seed 789
stage refiner_r50_clean refiner refiner_r50_clean --iters 6000 --batch 64 --encoder resnet50 --detail --size 256 \
  --init weights/refiner_r50_detail/best.pth --lr 0.0002 --label-shift 0.5 --seed 798
stage refiner_native_split refiner refiner_native_split --iters 6000 --batch 96 --init weights/refiner_aligned/best.pth \
  --lr 0.0001 --label-shift 0.5 --native-points 8192 --native-weight 2 --encoder-lr 0.5 --seed 1101
stage refiner_native_context refiner refiner_native_context --iters 8000 --batch 64 --init weights/refiner_native_split/best.pth \
  --lr .00015 --label-shift .5 --native-points 8192 --native-weight 2 --encoder-lr .5 --size 256 --min-side 96 --seed 1501
stage refiner_dinov2_context refiner refiner_dinov2_context --split train --iters 8000 --batch 64 \
  --init weights/refiner_native_context/best.pth --dino --dino-kind dinov2 --lr .0001 --label-shift .5 \
  --native-points 8192 --encoder-lr .3 --dino-lr .1 --size 256 --min-side 96 --seed 2501
stage refiner_r50_context refiner refiner_r50_context --split train --iters 8000 --batch 64 \
  --init weights/refiner_r50_clean/best.pth --encoder resnet50 --detail --lr .00015 --label-shift .5 \
  --native-points 8192 --encoder-lr .5 --size 256 --min-side 96 --seed 2701
stage refiner_dinov2_context_full refiner refiner_dinov2_context_full --split full --iters 8000 --batch 64 \
  --init weights/refiner_dinov2_context/best.pth --dino --dino-kind dinov2 --lr .00006 --label-shift .5 \
  --native-points 8192 --encoder-lr .3 --dino-lr .1 --size 256 --min-side 96 --seed 3501
stage refiner_r50_context_full refiner refiner_r50_context_full --split full --iters 8000 --batch 64 \
  --init weights/refiner_r50_context/best.pth --encoder resnet50 --detail --lr .00007 --label-shift .5 \
  --native-points 8192 --encoder-lr .5 --size 256 --min-side 96 --seed 3502
stage refiner_r101_context_split refiner refiner_r101_context_split --split train --iters 8000 --batch 64 \
  --init weights/refiner_r50_context/best.pth --encoder resnet101 --detail --grow-encoder --lr .0001 --label-shift .5 \
  --native-points 8192 --encoder-lr .3 --size 256 --min-side 96 --seed 4001
stage refiner_r101_context_full refiner refiner_r101_context_full --split full --iters 8000 --batch 64 \
  --init weights/refiner_r101_context_split/best.pth --encoder resnet101 --detail --lr .00007 --label-shift .5 \
  --native-points 8192 --encoder-lr .3 --size 256 --min-side 96 --seed 4201
# Pixel corrector (its torch seed is fixed inside the script).
stage pixel_raw_context_split pixel pixel_raw_context_split --split train --iters 8000 --batch 64 --lr .0003 \
  --base weights/refiner_r50_context/best.pth --base-encoder resnet50 --base-detail --base-size 256 \
  --base-min-side 96 --teacher-tta --raw-input
stage pixel_raw_context_full pixel pixel_raw_context_full --split full --iters 6000 --batch 64 --lr .0001 \
  --init weights/pixel_raw_context_split/best.pth --base weights/refiner_r50_context_full/ema.pth \
  --base-encoder resnet50 --base-detail --base-size 256 --base-min-side 96 --teacher-tta --raw-input \
  --second-base weights/refiner_dinov2_context_full/ema.pth
fi

# ================================================================ group sat
if want sat; then
stage sat_detector_fixed d2 sat_detector_fixed --split full --hybrid --dino-freeze 6 --fusion-scale .25 \
  --init weights/r50_full/ema.pth --iters 16000 --batch 8 --lr .0001 --backbone-lr .25 --dino-lr .2 --fusion-lr 2 \
  --save-every 1000 --ema .9995 --sizes 896,1024,1152 --seed 2101
# The schedule is defined over 8000 steps; the step-4000 EMA is kept and training stops there.
stage sat_micro_full watched keep-ema weights/sat_micro_full "$SAT_MICRO_EMA_STEP" ema_004000.pth -- \
  d2 sat_micro_full --split full --hybrid --dino-kind sat --dino-freeze 6 --dino-lr .1 --fusion-lr 1 --fusion-scale .25 \
  --init weights/sat_detector_fixed/ema.pth --iters 8000 --batch 8 --lr .00006 --backbone-lr .5 --ema .9995 \
  --crop-size 384 --crop-prob .9 --sizes 896,1024,1152 --save-every 1000 --seed 8901
fi

# ================================================================ group dinov2
if want dinov2; then
stage dinov2_detector_full d2 dinov2_detector_full --split full --hybrid --dino-kind dinov2 --dino-freeze 6 \
  --fusion-scale .25 --init weights/r50_full/ema.pth --iters 12000 --batch 8 --lr .0001 --backbone-lr .25 \
  --dino-lr .2 --fusion-lr 2 --save-every 1000 --ema .9995 --sizes 896,1024,1152 --seed 3602
stage dinov2_tiled_full d2 dinov2_tiled_full --split full --hybrid --dino-kind dinov2 --dino-freeze 6 \
  --fusion-scale .25 --init weights/dinov2_detector_full/ema.pth --iters 12000 --batch 8 --lr .00006 \
  --backbone-lr .5 --dino-lr .1 --fusion-lr 1 --ema .9995 --sizes 896,1024,1152 --crop-size 512 --crop-prob .75 \
  --save-every 1000 --seed 4901
fi

# ================================================================ group r50
if want r50; then
stage r50_tiled_full d2 r50_tiled_full --split full --init weights/r50_full/ema.pth --iters 16000 --batch 8 \
  --lr .00015 --backbone-lr .5 --ema .9995 --sizes 896,1024,1152 --crop-size 512 --crop-prob .75 --save-every 2000 --seed 3301
stage r50_micro_full d2 r50_micro_full --split full --init weights/r50_tiled_full/ema.pth --iters 10000 --batch 8 \
  --lr .00008 --backbone-lr .5 --ema .9995 --crop-size 384 --crop-prob .9 --sizes 896,1024,1152 --save-every 1000 --seed 5201
stage grown_r101_full d2 grown_r101_full --split full --depth 101 --grow-r101 --init weights/r50_full/ema.pth \
  --iters 10000 --batch 8 --lr .0001 --backbone-lr .5 --ema .9995 --sizes 896,1024,1152,1280 --save-every 1000 --seed 4002
stage r101_full d2 r101_full --split full --config configs/r101_strong.yaml --init weights/r101_imagenet.pkl \
  --iters 20000 --batch 8 --lr .0002 --backbone-lr .5 --ema .9995 --sizes 896,1024,1152,1280 --save-every 2000 --seed 1301
fi

# ================================================================ group assemble: $OUT/main
assemble() {
  if [ "$DRYRUN" = 1 ]; then echo "RUN assemble"; return 0; fi
  local tmp="$OUT/main.tmp"
  rm -rf "$tmp"; mkdir -p "$tmp"
  cp -a "$RECIPE/infer/." "$tmp/"
  while read -r f; do
    [ -z "$f" ] && continue
    mkdir -p "$tmp/$(dirname "$f")"
    cp "$M/$f" "$tmp/$f"
  done < "$RECIPE/configs/final_weights.txt"
  rm -rf "$OUT/main"; mv "$tmp" "$OUT/main"
  (cd "$OUT/main" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
}
if want assemble; then
  rm -f "$WORK/done/assemble"
  stage assemble assemble
  log "pipeline ready in $OUT/main"
fi
