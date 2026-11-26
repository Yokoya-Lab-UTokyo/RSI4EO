#!/bin/bash
# OpenEarthMap land-cover segmentation from six labelled tiles: train the final three-model
# ensemble from the pretrained backbones, the labelled tiles and the unlabelled pool, on one GPU,
# then assemble the inference package.
#
# The chain is eight rounds of self-training: each round's teacher ensemble labels the 4,194
# unlabelled tiles (pixels below a confidence threshold are ignored; from round 6 on the teacher
# probabilities are kept for distillation), and the next students start from earlier students.
# Every training run, its snapshot, every teacher and every merge is fixed in this file.
#
# Environment:
#   RECIPE  this directory (read-only is fine)
#   WORK    scratch directory: checkpoints, pseudo-labels, logs
#   OUT     the inference package is written to $OUT/main/
#   SMOKE_TEST  1 = two steps per training run and eight tiles per labelling pass, to check the
#                chain end to end
# Every training run keeps its own fixed seed (--seed below). Finished steps are skipped when the
# script is started again with the same WORK.
# Expects /app/data/train (labelled tiles), /app/data/unlabeled/images and /opt/checkpoints.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
WORK=${WORK:?set WORK}
OUT=${OUT:?set OUT}
SMOKE=${SMOKE_TEST:-0}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
CODE=$RECIPE/code
UNL=/app/data/unlabeled/images
RUN=$WORK/run
PL=$RUN/pseudo
mkdir -p "$RUN/weights" "$RUN/logs" "$RUN/done" "$PL" "$OUT"
cd "$RUN"

# GPU memory trace of this job's GPU, for the README numbers.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" -l 30 >> "$OUT/gpu_memory.csv" 2>/dev/null &
    TRACE=$!
    trap 'kill $TRACE 2>/dev/null || true' EXIT
fi

step() {  # step <name> <command...>: run once, log to logs/<name>.log
    local name=$1; shift
    if [ -e "done/$name" ]; then echo "=== skip $name (done)"; return; fi
    local t0=$(date +%s)
    echo "=== $(date -u +%FT%TZ) start $name"
    "$@" > "logs/$name.log" 2>&1 || { echo "step $name failed"; tail -n 40 "logs/$name.log"; exit 1; }
    echo "=== $(date -u +%FT%TZ) done  $name ($(( $(date +%s) - t0 )) s)"
    tail -n 2 "logs/$name.log"
    touch "done/$name"
}

train() {  # train <name> "<snapshot steps read later>" [train_dino.py options...]
    local name=$1 keep=$2; shift 2
    local last=0 k
    for k in $keep; do [ "$k" -gt "$last" ] && last=$k; done
    if [ -e "done/train_$name" ]; then echo "=== skip train_$name (done)"; return; fi
    if [ "$SMOKE" = 1 ]; then
        step "train_$name" python "$CODE/train_dino.py" "$@" --out "weights/$name.pt" --iters 2 --save-every 1 --stop-at 2
        for k in $keep; do cp "weights/${name}_s2.pt" "weights/${name}_s$k.pt"; done
    else
        # The learning-rate schedule depends only on --iters, so stopping after the last snapshot
        # that is read later gives the same snapshots as running all iterations.
        step "train_$name" python "$CODE/train_dino.py" "$@" --out "weights/$name.pt" --stop-at "$last"
    fi
    # Keep only the snapshots that later steps read.
    local f s
    for f in weights/"$name".pt weights/"$name"_raw.pt weights/"$name"_s*.pt; do
        [ -e "$f" ] || continue
        s=${f#weights/${name}_s}; s=${s%.pt}
        case " $keep " in *" $s "*) ;; *) rm -f "$f" ;; esac
    done
}

label() {  # label <pass> <threshold> [infer.py options...]: label the unlabelled pool
    local name=$1 thr=$2; shift 2
    local limit=""
    [ "$SMOKE" = 1 ] && limit="--limit 8"
    if [ ! -e "done/label_$name" ]; then
        rm -rf "${PL:?}/$name"
        step "label_$name" python "$CODE/infer.py" --input "$UNL" --output "$PL/$name" --threshold "$thr" $limit "$@"
    fi
    if [ "$SMOKE" != 1 ]; then
        local want got
        want=$(find "$UNL" -maxdepth 1 \( -iname '*.tif' -o -iname '*.tiff' \) | wc -l)
        got=$(find "$PL/$name" -maxdepth 1 -name '*.png' | wc -l)
        [ "$want" = "$got" ] || { echo "label_$name: $got of $want tiles"; exit 1; }
    fi
    step "index_$name" python "$CODE/index_pseudo.py" "$PL/$name"
}

# Colour statistics of the unlabelled tiles (style augmentation of the ResNet-101 students).
step color_stats python "$RECIPE/tools/color_stats.py" styles.npy

train d2_frozen "1500" --backbone dinov2 --iters 1500 --crop 504 --seed 126 --save-every 250
train d3_frozen "500" --iters 1500 --save-every 250

# Round 1 labels: the first DINOv2 model (frozen encoder) alone, two flips, confidence 0.7.
label p1 0.7 --weights weights/d2_frozen_s1500.pt --crop 504 --stride 378 --tta 2

train d2_st_lora "2000" --backbone dinov2 --adaptation lora --rank 16 --iters 8000 --batch 16 --crop 504 --lr 0.0002 --encoder-lr 5e-05 --seed 311 --save-every 1000 --pseudo $PL/p1 --classmix 0.5 --save-all --resume weights/d2_frozen_s1500.pt
train d2_st_last4 "2000" --backbone dinov2 --adaptation last --adapt-from 20 --iters 8000 --batch 16 --crop 504 --lr 0.0002 --encoder-lr 5e-06 --seed 312 --save-every 1000 --pseudo $PL/p1 --classmix 0.5 --save-all --resume weights/d2_frozen_s1500.pt
train d3_st_lora "2000" --adaptation lora --rank 16 --iters 6000 --batch 16 --lr 0.0003 --encoder-lr 5e-05 --seed 316 --save-every 1000 --pseudo $PL/p1 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.5 --save-all --resume weights/d3_frozen_s500.pt

# Round 2 labels: two first-round students (504- and 756-pixel windows).
label p2 0.65 --config "$RECIPE/configs/teacher_round2.json"


step merge_d2_st_lora python "$CODE/merge_lora.py" weights/d2_st_lora_s2000.pt weights/d2_round2_full_init.pt

train d2_r2_full "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 2e-06 --rotate 0.25 --seed 502 --pseudo $PL/p2 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/d2_round2_full_init.pt
train dual_r2_frozen "2000" --backbone dual --iters 5000 --batch 16 --crop 504 --rotate 0.25 --seed 503 --save-every 1000 --pseudo $PL/p2 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.25 --save-all
train d3_r2_lora "4000" --adaptation lora --rank 16 --iters 4000 --batch 16 --lr 0.0001 --encoder-lr 2e-05 --seed 504 --pseudo $PL/p2 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.5 --save-all --resume weights/d3_st_lora_s2000.pt
train r101_r2 "10000" --backbone resnet101 --adaptation last --adapt-from 0 --iters 10000 --batch 16 --rotate 0.25 --seed 505 --save-every 1000 --pseudo $PL/p2 --pseudo-prob 0.67 --pseudo-weight 1.0 --pseudo-balanced 0.5 --style styles.npy --classmix 0.25 --save-all

# Round 3 labels: the dual-backbone (DINOv2 + DINOv3) model, three views.
label p3 0.65 --config "$RECIPE/configs/teacher_round3.json"

train d2_r3_full "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 1e-06 --rotate 0.25 --seed 601 --pseudo $PL/p3 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/d2_r2_full_s2000.pt
train dual_r3_frozen "1000" --backbone dual --iters 4000 --batch 16 --crop 504 --lr 0.0001 --rotate 0.25 --seed 602 --pseudo $PL/p3 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/dual_r2_frozen_s2000.pt
train d3_r3_lora "2000" --adaptation lora --rank 16 --iters 4000 --batch 16 --lr 0.0001 --encoder-lr 1e-05 --seed 603 --pseudo $PL/p3 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.5 --save-all --resume weights/d3_r2_lora_s4000.pt
train r101_r3 "5000" --backbone resnet101 --adaptation last --adapt-from 0 --iters 5000 --batch 16 --lr 0.0001 --encoder-lr 3e-05 --rotate 0.25 --seed 605 --save-every 1000 --pseudo $PL/p3 --pseudo-prob 0.67 --pseudo-weight 1.0 --pseudo-balanced 0.5 --style styles.npy --classmix 0.25 --save-all --resume weights/r101_r2_s10000.pt
train dual_r3_full "4000" --backbone dual --adaptation last --adapt-from 0 --iters 4000 --crop 504 --lr 0.0001 --encoder-lr 1e-06 --rotate 0.25 --seed 606 --save-every 1000 --pseudo $PL/p3 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/dual_r3_frozen_s1000.pt

step merge_d3_r3_lora python "$CODE/merge_lora.py" weights/d3_r3_lora_s2000.pt weights/d3_r3_merged.pt

train d3_r3_full "4000" --adaptation last --adapt-from 0 --iters 4000 --batch 16 --lr 0.0001 --encoder-lr 1e-06 --rotate 0.25 --seed 607 --save-every 1000 --pseudo $PL/p3 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/d3_r3_merged.pt
train d2_r3_online "2000 5000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 10000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 1e-06 --rotate 0.25 --seed 609 --save-every 1000 --pseudo $PL/p3 --pseudo-balanced 0.5 --online-threshold 0.75 --classmix 0.25 --save-all --resume weights/d2_r3_full_s2000.pt

# Round 4 labels: DINOv2 student (three views) + ResNet-101 student, class-wise weights.
label p4 0.65 --config "$RECIPE/configs/teacher_round4.json"

train d2_r4_full "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 6000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 1e-06 --rotate 0.25 --seed 701 --save-every 1000 --pseudo $PL/p4 --pseudo-balanced 0.5 --online-threshold 0.75 --classmix 0.25 --save-all --resume weights/d2_r3_online_s5000.pt

# Dual-backbone initialisation: dual_r3_full with the DINOv2 encoder of d2_r3_online (2,000 steps)
# and the DINOv3 encoder of d3_r3_full as its second encoder.
step init_dual_r4 python "$RECIPE/tools/combine_encoders.py" weights/dual_r4_init.pt weights/dual_r3_full_s4000.pt \
    weights/d2_r3_online_s2000.pt:encoder. weights/d3_r3_full_s4000.pt:encoder_aux.

train dual_r4_full "6000" --backbone dual --adaptation last --adapt-from 0 --iters 6000 --crop 504 --lr 0.0001 --encoder-lr 5e-07 --rotate 0.25 --seed 704 --save-every 1000 --pseudo $PL/p4 --pseudo-weight 1.0 --pseudo-balanced 0.5 --classmix 0.25 --save-all --resume weights/dual_r4_init.pt
train dual_r4_fixed "4000" --backbone dual --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 0.0 --rotate 0.25 --seed 715 --save-every 1000 --pseudo $PL/p4 --pseudo-balanced 0.5 --online-threshold 0.75 --freeze-encoder --classmix 0.25 --save-all --resume weights/dual_r4_full_s6000.pt

step init_d2_r4_scene python "$RECIPE/tools/scene_init.py" weights/d2_r4_full_s2000.pt weights/d2_r4_scene_init.pt

train d2_r4_scene "2000" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0002 --encoder-lr 5e-07 --seed 713 --save-every 1000 --pseudo $PL/p4 --pseudo-balanced 0.5 --cutmix 0.0 --online-threshold 0.75 --online-warmup 500 --save-all --resume weights/d2_r4_scene_init.pt

# Round 5 labels: d2_r4_full, three windows + whole-image view.
label p5 0.65 --config "$RECIPE/configs/teacher_round5.json"

train d2_r5_rate "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 3e-06 --rotate 0.25 --seed 801 --save-every 1000 --pseudo $PL/p5 --pseudo-balanced 0.5 --cutmix 0.0 --online-threshold 0.75 --classmix 0.25 --save-all --resume weights/d2_r4_full_s2000.pt
train d2_r5_scene "2000" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 4000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 5e-07 --seed 802 --save-every 1000 --pseudo $PL/p5 --pseudo-balanced 0.5 --cutmix 0.0 --online-threshold 0.75 --save-all --resume weights/d2_r4_scene_s2000.pt
train d2_r5_scene_native "1000" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 3000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 5e-07 --seed 823 --save-every 1000 --pseudo $PL/p5 --pseudo-balanced 0.5 --cutmix 0.0 --online-threshold 0.75 --online-warmup 500 --context-size 1008 --detach-context --save-all --resume weights/d2_r5_scene_s2000.pt
train dual_r5_online "1000" --backbone dual --adaptation last --adapt-from 0 --iters 4000 --crop 504 --lr 0.0001 --encoder-lr 5e-07 --rotate 0.25 --seed 804 --save-every 1000 --pseudo $PL/p5 --pseudo-balanced 0.5 --cutmix 0.0 --online-threshold 0.75 --classmix 0.25 --save-all --resume weights/dual_r4_fixed_s4000.pt
train d2_r5_pixel "500" --backbone dinov2 --adaptation last --adapt-from 0 --decoder pixel --iters 3000 --batch 24 --crop 504 --lr 0.0001 --encoder-lr 0.0 --rotate 0.25 --seed 824 --pseudo $PL/p5 --pseudo-balanced 0.5 --cutmix 0.0 --freeze-encoder --classmix 0.25 --save-all --resume weights/d2_r5_rate_s2000.pt

# Round 6 labels (with probabilities): d2_r5_rate and dual_r5_online, five views each.
label p6 0.65 --config "$RECIPE/configs/teacher_round6.json" --save-probabilities


# Whole-image-context student initialised from d2_r5_scene_native with the encoder of d2_r5_rate.
step init_scene_r6 python "$RECIPE/tools/combine_encoders.py" weights/scene_r6_init.pt weights/d2_r5_scene_native_s1000.pt \
    weights/d2_r5_rate_s2000.pt:encoder.

train d2_r6_distill "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 2000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 3e-06 --rotate 0.25 --seed 901 --pseudo $PL/p6 --pseudo-balanced 0.5 --cutmix 0.0 --classmix 0.25 --distill-weight 0.5 --save-all --resume weights/d2_r5_rate_s2000.pt
train pixel_r6_distill "2000" --backbone dinov2 --adaptation last --adapt-from 0 --decoder pixel --iters 2000 --batch 24 --crop 504 --lr 0.0001 --encoder-lr 0.0 --rotate 0.25 --seed 902 --pseudo $PL/p6 --pseudo-balanced 0.5 --cutmix 0.0 --freeze-encoder --classmix 0.25 --distill-weight 0.5 --save-all --resume weights/d2_r5_pixel_s500.pt
train scene_r6_static "500" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 2000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 5e-07 --seed 904 --pseudo $PL/p6 --pseudo-balanced 0.5 --cutmix 0.0 --context-size 1008 --detach-context --save-all --resume weights/scene_r6_init.pt
train scene_r6_joint "500" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 1500 --crop 504 --lr 5e-05 --encoder-lr 5e-07 --seed 914 --pseudo $PL/p6 --pseudo-balanced 0.5 --cutmix 0.0 --context-size 1008 --save-all --resume weights/scene_r6_static_s500.pt

# Round 7 labels (with probabilities): d2_r6_distill, five views.
label p7 0.65 --config "$RECIPE/configs/teacher_round7.json" --save-probabilities

train model_r7_fast_soft "2000" --backbone dinov2 --adaptation last --adapt-from 0 --iters 2000 --batch 16 --crop 504 --lr 0.0001 --encoder-lr 1e-05 --rotate 0.25 --seed 1001 --save-every 250 --pseudo $PL/p7 --pseudo-balanced 0.5 --cutmix 0.0 --classmix 0.25 --distill-weight 0.5 --save-all --resume weights/d2_r6_distill_s2000.pt
train model_r7_2 "250" --backbone dinov2 --adaptation last --adapt-from 0 --decoder pixel --iters 2000 --batch 24 --crop 504 --lr 0.0001 --encoder-lr 0.0 --rotate 0.25 --seed 1003 --save-every 250 --pseudo $PL/p7 --pseudo-balanced 0.5 --cutmix 0.0 --freeze-encoder --classmix 0.25 --distill-weight 0.5 --save-all --resume weights/pixel_r6_distill_s2000.pt
train model_r7_4 "2000" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 2000 --crop 504 --lr 5e-05 --encoder-lr 5e-07 --seed 1003 --save-every 250 --pseudo $PL/p7 --pseudo-balanced 0.5 --cutmix 0.0 --context-size 1008 --save-all --resume weights/scene_r6_joint_s500.pt

# Round 8 labels (with probabilities): model_r7_fast_soft, five views.
label p8 0.65 --config "$RECIPE/configs/teacher_round8.json" --save-probabilities

train model_r8_1 "1500" --backbone dinov2 --adaptation last --adapt-from 0 --decoder pixel --iters 1500 --batch 24 --crop 504 --lr 0.0001 --encoder-lr 0.0 --rotate 0.25 --seed 1102 --save-every 250 --pseudo $PL/p8 --pseudo-balanced 0.5 --cutmix 0.0 --freeze-encoder --classmix 0.25 --distill-weight 0.5 --save-all --resume weights/model_r7_2_s250.pt
train model_r8_2 "1000" --backbone dinov2_scene --adaptation last --adapt-from 0 --iters 1500 --crop 504 --lr 5e-05 --encoder-lr 5e-07 --seed 1103 --save-every 250 --pseudo $PL/p8 --pseudo-balanced 0.5 --cutmix 0.0 --context-size 1008 --save-all --resume weights/model_r7_4_s2000.pt

# Inference package: three students, five views each (inference.json).
rm -rf "$OUT/main"
mkdir -p "$OUT/main/weights"
cp "$RECIPE/infer/"* "$OUT/main/"
for f in model_r8_2_s1000 model_r8_1_s1500 model_r7_fast_soft_s2000; do cp "weights/$f.pt" "$OUT/main/weights/"; done
chmod -R a+rX "$OUT/main"
mkdir -p "$OUT/stage_logs" && cp logs/*.log "$OUT/stage_logs/" 2>/dev/null || true
echo "=== $(date -u +%FT%TZ) package ready: $OUT/main"
ls -la "$OUT/main" "$OUT/main/weights"
