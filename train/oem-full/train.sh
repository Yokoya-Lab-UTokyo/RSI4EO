#!/bin/bash
# Train the six networks of the OpenEarthMap full-label ensemble on one GPU, from the
# supplied training tiles (/app/data/train) and pretrained encoders (/opt/checkpoints),
# and assemble the inference pipeline in $OUT/main.
#
#   OUT=<output dir> WORK=<scratch dir> bash train.sh
#
# Stages run in dependency order. A finished stage leaves $WORK/stages/<name>/DONE and is
# skipped when the script is started again. SMOKE=1 runs every stage for SMOKE_STEPS
# updates (default 4) with one evaluation at the end, to check the whole chain end to end.
# DETERMINISTIC=0 turns off the deterministic cuDNN settings.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
: "${OUT:?set OUT}" "${WORK:?set WORK}"
SMOKE=${SMOKE:-0}
SMOKE_STEPS=${SMOKE_STEPS:-4}
DETERMINISTIC=${DETERMINISTIC:-1}

export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
export PYTHONPATH="$RECIPE/src/common"
CKPT=$WORK/checkpoints
mkdir -p "$WORK/stages" "$CKPT"

log() { echo "[train.sh $(date -u +%FT%TZ)] $*"; }

# stage <code revision> <run name> <final update> <training arguments...>
# Each update averages the gradients of two data streams (two data-parallel processes);
# --grad-accum 2 computes them one after the other on one GPU. The learning-rate schedule
# follows --steps; training stops after <final update>.
stage() {
    local revision=$1 name=$2 final=$3
    shift 3
    local dir=$WORK/stages/$name
    if [ -f "$dir/DONE" ]; then
        log "stage $name: already done"
        return
    fi
    rm -rf "$dir"
    mkdir -p "$dir"
    local control=(--grad-accum 2 --stop-step "$final" --max-seconds 1000000000 --deterministic "$DETERMINISTIC")
    if [ "$SMOKE" = 1 ]; then
        control=(--grad-accum 2 --stop-step "$SMOKE_STEPS" --eval-every "$SMOKE_STEPS" --max-seconds 1000000000
                 --deterministic "$DETERMINISTIC")
    fi
    log "stage $name: code $revision, stop after update ${control[3]}"
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=timestamp,memory.used,utilization.gpu \
        --format=csv,noheader -l 30 > "$dir/gpu.log" 2>&1 &
    local monitor=$!
    (cd "$dir" && python3 "$RECIPE/src/$revision/train_dino.py" --name "$name" "$@" "${control[@]}") \
        > "$dir/console.log" 2>&1 || { kill $monitor; tail -n 40 "$dir/console.log"; log "stage $name failed"; exit 1; }
    kill $monitor || true
    tail -n 3 "$dir/console.log"
    log "stage $name: peak GPU memory $(cut -d, -f2 "$dir/gpu.log" | sort -n | tail -n 1)"
    touch "$dir/DONE"
}

# take <run name> <update> <output file>: copy the EMA weights of one update of a stage.
take() {
    local any=()
    [ "$SMOKE" = 1 ] && any=(--any-step)
    python3 "$RECIPE/tools/take_checkpoint.py" --stage-dir "$WORK/stages/$1" --name "$1" --step "$2" \
        --output "$3" "${any[@]}"
}

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# The stages form five independent chains (groups), which may run as separate single-GPU
# jobs sharing one $WORK; "assemble" then builds the pipeline. Without a group (or with
# "all") everything runs in order in one job.
GROUP=${1:-all}
case "$GROUP" in all|dinov2|strong|fresh|sat|uper|assemble) ;; *) echo "unknown group $GROUP"; exit 2 ;; esac
log "recipe $RECIPE, work $WORK, out $OUT, smoke $SMOKE, group $GROUP"

group_dinov2() {
    # 1. DINOv2-L DPT on the 2,530-tile development split; its update-10000 EMA weights
    #    initialise stages 2 and 3.
    stage rev_a dino_v2 10000 \
        --variant v2_dpt --steps 14000 --batch-size 12 --crop 512 --encoder-lr 3e-5 --head-lr 3e-4 \
        --rotate-prob .3 --full-val --eval-every 2000 --workers 8 --seed 902
    take dino_v2 10000 "$CKPT/dino_v2_best.pt"

    # 2. Ensemble member: fine-tune of stage 1 on all 2,700 labelled tiles.
    stage rev_b v2_all 5000 \
        --variant v2_dpt --resume "$CKPT/dino_v2_best.pt" --steps 5000 --batch-size 12 --crop 512 \
        --encoder-lr 5e-6 --head-lr 6e-5 --warmup 200 --all-data --rotate-prob .3 --full-val \
        --eval-every 1000 --save-every 1000 --workers 8 --seed 9301
    take v2_all 5000 "$CKPT/v2_all_last.pt"

    # 3. Ensemble member: larger-crop fine-tune of stage 1 (update 1000).
    stage rev_e v2_large 1000 \
        --variant v2_dpt --resume "$CKPT/dino_v2_best.pt" --steps 8000 --batch-size 8 --crop 768 --regions \
        --encoder-lr 6e-6 --head-lr 7e-5 --warmup 300 --drop-path .05 --rotate-prob .25 --whole-prob .2 \
        --full-val --eval-every 1000 --save-every 1000 --keep-every 2000 --workers 6 --seed 8076
    take v2_large 1000 "$CKPT/v2_large_1000.pt"
}

group_strong() {
    # 5. Ensemble member: strongly regularised 256-channel DINOv2-L DPT on the development split
    #    (update 8000 of a 30000-update schedule).
    stage rev_c v2_strong 8000 \
        --variant v2_dpt --steps 30000 --batch-size 12 --crop 640 --channels 256 --encoder-lr 2e-5 \
        --head-lr 3e-4 --layer-decay .85 --drop-path .15 --warmup 1000 --weight-decay .05 \
        --color-strength .35 --cutmix .2 --label-smoothing .02 --grad-clip 1 --rotate-prob .3 \
        --whole-prob .1 --ema .9997 --full-val --eval-every 2000 --save-every 2000 --workers 8 --seed 8117
    take v2_strong 8000 "$CKPT/v2_strong_8000.pt"
}

group_fresh() {
    # 4. Ensemble member: DINOv2-L DPT trained on all labelled tiles; mean of updates 10k/12k/14k.
    stage rev_d v2_full_scratch 14000 \
        --variant v2_dpt --steps 14000 --batch-size 12 --crop 512 --all-data --rotate-prob .3 --full-val \
        --eval-every 2000 --save-every 2000 --keep-every 2000 --workers 6 --seed 902
    for update in 10000 12000 14000; do
        take v2_full_scratch $update "$CKPT/v2_full_scratch_$update.pt"
    done
    if [ ! -f "$CKPT/v2_fresh_average.pt" ]; then
        python3 "$RECIPE/tools/average_weights.py" \
            --inputs "$CKPT/v2_full_scratch_10000.pt" "$CKPT/v2_full_scratch_12000.pt" "$CKPT/v2_full_scratch_14000.pt" \
            --weights 1 1 1 --output "$CKPT/v2_fresh_average.pt.tmp"
        mv "$CKPT/v2_fresh_average.pt.tmp" "$CKPT/v2_fresh_average.pt"
    fi
}

group_sat() {
    # 6. DINOv3-SAT DPT on all labelled tiles; update 8000 initialises stage 7.
    stage rev_e sat_full_scratch 8000 \
        --steps 12000 --batch-size 8 --crop 768 --regions --all-data --encoder-lr 3e-5 --head-lr 3e-4 \
        --warmup 500 --rotate-prob .3 --whole-prob .1 --full-val --eval-every 2000 --save-every 2000 \
        --keep-every 2000 --workers 6 --seed 2067
    take sat_full_scratch 8000 "$CKPT/sat_full_scratch_8000.pt"

    # 7. Ensemble member: 1024-pixel-crop fine-tune of stage 6 on all labelled tiles (update 2000).
    stage rev_g sat_context_all 2000 \
        --resume "$CKPT/sat_full_scratch_8000.pt" --regions --all-data --steps 6000 --batch-size 4 \
        --crop 1024 --encoder-lr 3e-6 --head-lr 4e-5 --warmup 300 --drop-path .05 --rotate-prob .3 \
        --whole-prob .2 --full-val --eval-every 2000 --save-every 2000 --keep-every 2000 --workers 6 --seed 8261
    take sat_context_all 2000 "$CKPT/sat_context_all_2000.pt"
}

group_uper() {
    # 8. DINOv2-L UPerNet on the development split; update 12000
    #    initialises stage 9.
    stage rev_f v2_uper 12000 \
        --variant v2_dpt --decoder uper --channels 256 --regions --steps 18000 --batch-size 8 --crop 640 \
        --encoder-lr 2e-5 --head-lr 3e-4 --layer-decay .9 --drop-path .1 --warmup 500 --rotate-prob .3 \
        --whole-prob .1 --full-val --val-tta 4 --eval-every 2000 --save-every 2000 --keep-every 2000 \
        --workers 6 --seed 5549
    take v2_uper 12000 "$CKPT/v2_uper_late_parent.pt"

    # 9. Ensemble member: 768-pixel-crop fine-tune of stage 8 on all labelled tiles (update 2000).
    stage rev_g v2_uper_late_all 2000 \
        --variant v2_dpt --decoder uper --channels 256 --regions --all-data \
        --resume "$CKPT/v2_uper_late_parent.pt" --steps 4000 --batch-size 6 --crop 768 --encoder-lr 2e-6 \
        --head-lr 3e-5 --layer-decay .9 --drop-path .05 --warmup 300 --rotate-prob .3 --whole-prob .15 \
        --full-val --eval-every 2000 --save-every 2000 --keep-every 2000 --workers 6 --seed 8569 --max-seconds 3600
    take v2_uper_late_all 2000 "$CKPT/v2_uper_late_all_2000.pt"
}

# Inference pipeline: code and ensemble configuration of the final model, and its six networks.
assemble() {
    local file
    for file in sat_context_all_2000 v2_all_last v2_fresh_average v2_strong_8000 v2_large_1000 v2_uper_late_all_2000; do
        [ -f "$CKPT/$file.pt" ] || { log "missing $CKPT/$file.pt"; exit 1; }
    done
    MAIN=$OUT/main
    rm -rf "$MAIN"
    mkdir -p "$MAIN/weights"
    cp "$RECIPE/infer/run.sh" "$RECIPE/infer/infer_dino.py" "$RECIPE/infer/dino_model.py" "$MAIN/"
    cp "$RECIPE/configs/inference.json" "$MAIN/inference.json"
    chmod +x "$MAIN/run.sh"
    cp "$CKPT/sat_context_all_2000.pt" "$CKPT/v2_all_last.pt" "$CKPT/v2_fresh_average.pt" \
       "$CKPT/v2_strong_8000.pt" "$CKPT/v2_large_1000.pt" "$CKPT/v2_uper_late_all_2000.pt" "$MAIN/weights/"
    python3 "$RECIPE/tools/strip_paths.py" --prefix "$WORK/" "$MAIN"/weights/*.pt
    (cd "$MAIN" && sha256sum weights/*.pt) | tee "$OUT/weights.sha256"
    log "pipeline assembled in $MAIN"
}

case "$GROUP" in
    all) group_dinov2; group_strong; group_fresh; group_sat; group_uper; assemble ;;
    assemble) assemble ;;
    *) "group_$GROUP" ;;
esac
