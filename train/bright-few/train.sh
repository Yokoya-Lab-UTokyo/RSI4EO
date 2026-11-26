#!/bin/bash
# BRIGHT building-damage segmentation (optical + SAR pairs, 4 classes) from 14 labelled pairs:
# train the dense student, the building localizer and the building-level damage classifier
# from the pretrained backbones, the labelled pairs and 2,904 unlabelled pairs, on one GPU,
# then assemble the inference package.
#
# Ten rounds of self-training. Each round a fixed teacher (configs/teacher_round<k>.json) labels
# the unlabelled pairs and stores per-pixel probabilities (/app/cache/pseudo_v<k>.npy); students
# of the next round start from earlier students. Building-level targets for the classifier are
# cut from the same probabilities (prepare_objects.py). SAR encoders are adapted to the optical
# DINO features on the unlabelled pairs before they are used.
#
# Environment:
#   RECIPE  this directory (read-only is fine)
#   WORK    scratch directory for checkpoints and logs
#   OUT     the inference package is written to $OUT/main/
#   SMOKE_TEST  1 = two steps per training run and eight pairs per labelling pass; the cached
#                probabilities are then one-hot maps of the labelled pairs, to check the chain end to end
# Every script keeps its own fixed seed. A finished step is skipped when train.sh is started
# again with the same WORK. Caches go to /app/cache (several 12 GB arrays; old rounds are deleted).
# Expects /app/data/train, /app/data/unlabeled and /opt/checkpoints.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
WORK=${WORK:?set WORK}
OUT=${OUT:?set OUT}
SMOKE=${SMOKE_TEST:-0}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6
CODE=$RECIPE/code
STAGES=$RECIPE/stages
CFG=$RECIPE/configs
C=/app/cache
RUN=$WORK/run
mkdir -p "$RUN/weights" "$RUN/logs" "$RUN/done" "$C" "$OUT"
cd "$RUN"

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

train() {  # train <name> <code dir> <script> "<snapshot steps read later>" [options...]
    # Runs <script> --out weights/<name>.pt; stops after the last listed snapshot (the learning-rate
    # schedule depends only on --iters / --schedule-iters, so earlier steps are unchanged).
    local name=$1 dir=$2 script=$3 keep=$4; shift 4
    local last=0 k stop=()
    for k in $keep; do [ "$k" -gt "$last" ] && last=$k; done
    if [ "$SMOKE" = 1 ]; then
        case $script in
            train_advanced.py) stop=(--iters 2 --val-every 1) ;;
            pretrain_sar.py) stop=(--iters 2) ;;
            *) stop=(--iters 2 --save-every 2) ;;
        esac
        step "train_$name" python "$dir/$script" "$@" --out "weights/$name.pt" "${stop[@]}"
        for k in $keep; do [ -e "weights/${name}_$k.pt" ] || cp "weights/${name}_2.pt" "weights/${name}_$k.pt"; done
    else
        grep -q -- "--stop-at" "$dir/$script" && stop=(--stop-at "$last")
        step "train_$name" python "$dir/$script" "$@" --out "weights/$name.pt" "${stop[@]}"
    fi
}

label() {  # label <round>: teacher of that round on the unlabelled pairs -> /app/cache/pseudo_v<round>.npy
    local k=$1 limit=()
    [ "$SMOKE" = 1 ] && limit=(--limit 8)
    if [ ! -e "done/cache_pseudo_v$k" ]; then
        [ -e "done/label_v$k" ] || rm -rf "$RUN/pseudo_v$k"
        step "label_v$k" python "$CODE/predict_advanced.py" --input /app/data/unlabeled --output "$RUN/pseudo_v$k" \
            --manifest "$CFG/teacher_round$k.json" --save-probs --rank 0 --world 1 "${limit[@]}"
        if [ "$SMOKE" = 1 ]; then
            python "$RECIPE/tools/fill_missing.py" "$RUN/pseudo_v$k"
        else
            local want got
            want=$(python -c "import json;print(len(json.load(open('$C/names.json'))))")
            got=$(find "$RUN/pseudo_v$k" -name '*_probs.png' | wc -l)
            [ "$got" = "$want" ] || { echo "label_v$k: $got of $want probability maps"; exit 1; }
        fi
        step "cache_pseudo_v$k" python "$CODE/cache_probs.py" "$RUN/pseudo_v$k" "$C/pseudo_v$k.npy"
        rm -rf "$RUN/pseudo_v$k"
    fi
}

objects() {  # objects <round>: building-level targets from that round's probabilities
    step "prepare_objects_v$1" python "$CODE/prepare_objects.py" --pseudo "$C/pseudo_v$1.npy" --out "$C/objects_v$1"
}

forget() {  # forget <round>: drop caches no later step reads
    rm -rf "$C/pseudo_v$1.npy" "$C/objects_v$1"
}

# Unlabelled pairs as one array (/app/cache/unlabeled.npy, names.json).
step cache_unlabeled python "$CODE/cache_unlabeled.py"

# ---- Round 0: labelled pairs only (DINOv3 optical features, ResNet SAR branch).
# dino_hold trains on the left 768 columns of each labelled pair and keeps the step that scores
# best on the remaining columns (dino_hold_best.pt).
train dino_hold "$CODE" train_advanced.py "" --holdout --iters 1600 --batch 12 --val-every 200
train dino_tune_full "$CODE" train_advanced.py "" --tune-dino 4 --iters 3000 --batch 16 --val-every 1000 --seed 35
label 1

# ---- SAR adaptation on the unlabelled pairs: ResNet-34 SAR encoder regressed onto optical DINOv3
# features; then the DINOv3 SAR transformer aligned to the optical one (centre from feature_stats).
train sar_pretrained "$CODE" pretrain_sar.py "" --iters 15000
step feature_stats env PYTHONPATH="$CODE" python "$RECIPE/tools/feature_stats.py"
train sar_dino_pretrained "$CODE" pretrain_dino_sar.py "9000 18000" --iters 18000 --batch 24
cp weights/sar_dino_pretrained_9000.pt weights/sar_dino_9000.pt

# ---- Round 1.
train semi_v1 "$STAGES/semi_0351" train_semi.py "8000" --resume weights/dino_hold_best.pt --pseudo $C/pseudo_v1.npy --iters 8000 --batch 12 --save-every 2000 --seed 51
train semi_strong "$STAGES/semi_0403" train_semi.py "6000" --resume weights/dino_hold_best.pt --pseudo $C/pseudo_v1.npy --iters 6000 --batch 12 --save-every 2000 --unsup-weight 4 --seed 61
label 2

# ---- Round 2.
train dino_cross_full "$CODE" train_advanced.py "" --sar-dino --adapted-sar --dino-difference --sar-dino-pretrained weights/sar_dino_9000.pt --sar-pretrained weights/sar_pretrained.pt --freeze-sar --dropout .1 --iters 3000 --batch 16 --lr .0004 --encoder-lr .00003 --val-every 1000 --seed 29
train semi_dinov2 "$STAGES/semi_0450" train_semi.py "8000" --resume weights/semi_v1_8000.pt --pseudo $C/pseudo_v2.npy --foundation v2 --iters 8000 --batch 12 --save-every 2000 --unsup-weight 1.5 --lr .0003 --encoder-lr .000015 --feature-dropout .1 --seed 121
train localizer_v2 "$CODE" train_localizer.py "6000" --resume weights/semi_dinov2_8000.pt --pseudo $C/pseudo_v2.npy --iters 6000 --batch 16 --save-every 2000 --seed 291
train semi_ema "$STAGES/semi_0438" train_semi.py "7000" --resume weights/semi_v1_8000.pt --pseudo $C/pseudo_v2.npy --iters 7000 --batch 12 --save-every 2000 --unsup-weight 1.5 --lr .00010 --encoder-lr .00001 --ema --feature-dropout .2 --seed 91
train semi_cross "$STAGES/semi_0438" train_semi.py "6000" --resume weights/dino_cross_full.pt --pseudo $C/pseudo_v2.npy --sar-dino-pretrained weights/sar_dino_pretrained.pt --tune-sar-dino 4 --iters 6000 --batch 12 --save-every 2000 --unsup-weight 2 --lr .00015 --encoder-lr .000015 --seed 111
train localizer "$CODE" train_localizer.py "6000" --resume weights/semi_v1_8000.pt --pseudo $C/pseudo_v2.npy --iters 6000 --batch 16 --save-every 2000 --seed 101
objects 2
train objects "$CODE" train_objects.py "8000" --root $C/objects_v2 --iters 8000 --batch 64
train objects_dino "$CODE" train_objects.py "6000" --root $C/objects_v2 --dino --iters 6000 --batch 48 --seed 211
forget 1

# ---- Round 3.
label 3
objects 3
train objects_dino_drop "$CODE" train_objects.py "6000" --root $C/objects_v3 --dino --object-resume weights/objects_dino_6000.pt --optical-drop .5 --iters 6000 --batch 48 --lr .00010 --encoder-lr .000004 --seed 241
train semi_swin_v3 "$CODE" train_semi.py "2000" --resume weights/semi_ema_7000.pt --pseudo $C/pseudo_v3.npy --sar-backbone swin --foreground-sample .5 --feature-dropout .2 --iters 10000 --batch 12 --save-every 2000 --unsup-weight 1.5 --threshold .75 --lr .0002 --encoder-lr .00002 --seed 221
forget 2

# ---- Round 4.
label 4
train semi_swin_hier_v4 "$CODE" train_semi.py "2000" --resume weights/semi_swin_v3_2000.pt --pseudo $C/pseudo_v4.npy --iters 8000 --batch 12 --save-every 2000 --unsup-weight 2 --sup-weight .5 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00012 --encoder-lr .00001 --seed 331
train semi_swin_dinov2_v4 "$CODE" train_semi.py "2000" --resume weights/semi_swin_v3_2000.pt --pseudo $C/pseudo_v4.npy --foundation v2 --iters 8000 --batch 12 --save-every 2000 --unsup-weight 2 --sup-weight .75 --threshold .75 --foreground-sample .35 --feature-dropout .2 --lr .00015 --encoder-lr .00001 --seed 441
train semi_lora_v4 "$CODE" train_semi.py "2000" --resume weights/semi_swin_v3_2000.pt --pseudo $C/pseudo_v4.npy --iters 8000 --batch 8 --save-every 2000 --unsup-weight 2 --sup-weight .5 --threshold .75 --foreground-sample .35 --feature-dropout .25 --lr .00012 --encoder-lr .000008 --dino-lr .00006 --lora-rank 8 --lora-layers 8 --seed 361
forget 3

# ---- Round 5.
label 5
train semi_hier_v5 "$CODE" train_semi.py "2000" --resume weights/semi_swin_hier_v4_2000.pt --pseudo $C/pseudo_v5.npy --iters 6000 --batch 12 --save-every 2000 --unsup-weight 2 --sup-weight .5 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00008 --encoder-lr .000006 --seed 491
train semi_dinov2_v5 "$CODE" train_semi.py "2000" --resume weights/semi_swin_dinov2_v4_2000.pt --pseudo $C/pseudo_v5.npy --iters 6000 --batch 12 --save-every 2000 --unsup-weight 2 --sup-weight .5 --threshold .75 --foreground-sample .35 --feature-dropout .25 --lr .00008 --encoder-lr .000006 --seed 481
forget 4

# ---- Round 6.
label 6
# Two-step run of the DINOv2 SAR alignment: its first use computes the centre of the optical
# DINOv2 features (weights/feature_stats_v2.pt) on building-focused crops of round-6 labels.
step sar_v2_stats python "$CODE/pretrain_dino_sar.py" --foundation v2 --iters 2 --batch 12 --crop 224 --pseudo $C/pseudo_v6.npy --building-focus --multilayer --out weights/sar_v2_stats.pt
train semi_dinov2_v6 "$CODE" train_semi.py "1000" --resume weights/semi_dinov2_v5_2000.pt --pseudo $C/pseudo_v6.npy --iters 4000 --schedule-iters 6000 --batch 12 --save-every 1000 --unsup-weight 2 --sup-weight .5 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00008 --encoder-lr .000006 --seed 601
forget 5

# ---- Round 7.
label 7
objects 7
train sar_dinov2_pretrained "$CODE" pretrain_dino_sar.py "6000 18000" --foundation v2 --iters 18000 --batch 24 --crop 224 --pseudo $C/pseudo_v7.npy --building-focus --multilayer --lr .00002 --save-every 6000
train semi_v3_low_v7 "$CODE" train_semi.py "500" --resume weights/semi_hier_v5_2000.pt --pseudo $C/pseudo_v7.npy --iters 2000 --schedule-iters 6000 --batch 12 --save-every 250 --unsup-weight 2 --sup-weight .5 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00004 --encoder-lr .000003 --seed 681
train objects_v2_area_v7 "$CODE" train_objects.py "1000" --root $C/objects_v7 --object-resume weights/objects_dino_drop_6000.pt --dino --foundation v2 --sar-pretrained weights/sar_dinov2_pretrained_6000.pt --optical-drop .5 --label-fraction .35 --pseudo-weight 1 --area-power .5 --iters 6000 --save-every 1000 --batch 48 --lr .00012 --encoder-lr .000006 --seed 701
forget 6

# ---- Round 8.
label 8
objects 8
train semi_v2_v8 "$CODE" train_semi.py "1000" --resume weights/semi_dinov2_v6_1000.pt --pseudo $C/pseudo_v8.npy --iters 2000 --schedule-iters 6000 --batch 12 --save-every 250 --unsup-weight 2 --sup-weight .5 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .000025 --encoder-lr .000002 --seed 751
train objects_v2_standard_v8 "$CODE" train_objects.py "500" --root $C/objects_v8 --object-resume weights/objects_v2_area_v7_1000.pt --dino --foundation v2 --sar-pretrained weights/sar_dinov2_pretrained_18000.pt --optical-drop 0.5 --area-power .5 --label-fraction 0.35 --pseudo-weight 1 --iters 2500 --save-every 500 --batch 48 --lr .00004 --encoder-lr .000002 --seed 771
step average_v8 python "$CODE/average_checkpoints.py" --out weights/objects_v2_swa_v8.pt --weights .5 .5 -- weights/objects_v2_area_v7_1000.pt weights/objects_v2_standard_v8_500.pt
forget 7

# ---- Round 9.
label 9
objects 9
train semi_v3_v9 "$CODE" train_semi.py "500" --resume weights/semi_v3_low_v7_500.pt --pseudo $C/pseudo_v9.npy --iters 1500 --schedule-iters 6000 --batch 12 --save-every 500 --unsup-weight 2 --sup-weight .25 --pseudo-warmup 0 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00002 --encoder-lr .000002 --seed 811
train objects_v2_v9 "$CODE" train_objects.py "750" --root $C/objects_v9 --object-resume weights/objects_v2_area_v7_1000.pt --dino --foundation v2 --sar-pretrained weights/sar_dinov2_pretrained_18000.pt --optical-drop .5 --area-power .5 --label-fraction .35 --pseudo-weight 1 --size 280 --iters 1000 --save-every 250 --batch 48 --lr .00002 --encoder-lr .000001 --seed 821
step average_final python "$CODE/average_checkpoints.py" --out weights/objects_v2_swa_final.pt --weights .5 .5 -- weights/objects_v2_swa_v8.pt weights/objects_v2_v9_750.pt
forget 8

# ---- Round 10.
label 10
train semi_v3_context_v10 "$CODE" train_semi.py "500" --resume weights/semi_v3_v9_500.pt --pseudo $C/pseudo_v10.npy --crop 768 --iters 1000 --schedule-iters 6000 --batch 4 --save-every 500 --unsup-weight 2 --sup-weight .25 --pseudo-warmup 0 --threshold .7 --hierarchical-pseudo --foreground-sample .35 --feature-dropout .25 --lr .00001 --encoder-lr .000001 --seed 831
forget 9

# ---- Inference package: dense student, localizer, building classifier (pipeline.json).
rm -rf "$OUT/main"
mkdir -p "$OUT/main/weights"
cp "$RECIPE/infer/"* "$OUT/main/"
for f in semi_v3_context_v10_500 localizer_v2_6000 objects_v2_swa_final; do cp "weights/$f.pt" "$OUT/main/weights/"; done
chmod -R a+rX "$OUT/main"
mkdir -p "$OUT/stage_logs" && cp logs/*.log "$OUT/stage_logs/" 2>/dev/null || true
echo "=== $(date -u +%FT%TZ) package ready: $OUT/main"
ls -la "$OUT/main" "$OUT/main/weights"
