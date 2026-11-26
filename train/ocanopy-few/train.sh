#!/bin/bash
# Open-Canopy (1,000 labelled tiles): train the 23 networks and 2 pseudo-label sets that lead to
# the six networks of the final ensemble, on one GPU, then assemble the inference pipeline in
# $OUT/main. Stages run in dependency order; see README.md for the graph.
#
# Fixed steps: wherever a network is initialised from another run, the source weights are the
# EMA checkpoint at a fixed step (weights/<run>_s<step>.pt). A run's learning-rate schedule
# always spans its full --iters; the run stops after the last step that is needed.
#
# Environment: OUT (output root), WORK (scratch), SMOKE_TEST=1 for a short end-to-end test
# (SMOKE_STEPS updates per run, SMOKE_PSEUDO_TILES tiles per pseudo-label set),
# TRAIN_SEED (random seed of the pseudo-label generators; default 20261124).
#
# Usage: train.sh [SEGMENT]  (or TRAIN_STAGE=SEGMENT). SEGMENT is one of the groups in the
# SEGMENTS table below, run as one single-GPU job sharing WORK with the others (README.md,
# "Parallel jobs"); "all" or nothing runs every stage in order.
# TRAIN_STAGES (optional, manual override): space-separated stage names. Stage names: data, each
# run name below, pseudo_v3 / pseudo_v4_16k (whole set, or a shard written as NAME@RANK/WORLD,
# e.g. pseudo_v3@2/4), assemble. A stage whose marker exists is skipped; a stage whose inputs are
# missing fails.
set -euo pipefail
RECIPE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:?set OUT}"
WORK="${WORK:?set WORK}"
SMOKE="${SMOKE_TEST:-0}"
export TRAIN_SEED="${TRAIN_SEED:-20261124}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CANOPY_CACHE="$WORK/cache_labels"
export CANOPY_CUDNN_DETERMINISTIC="${CANOPY_CUDNN_DETERMINISTIC:-1}"
mkdir -p "$WORK" "$OUT"
cd "$WORK"
mkdir -p weights logs code

die() { echo "[train.sh] ERROR: $*" >&2; exit 1; }
CODE="$WORK/code"

# Segments: groups of stages run as one single-GPU job (README.md, "Parallel jobs"). The segment
# is given as $1 or TRAIN_STAGE; "all" (or nothing) runs every stage in order. TRAIN_STAGES, if
# set, overrides both with an explicit stage list.
declare -A SEGMENTS=(
    [data]="data"
    [nir]="dino12 dino12_fullres dino_nir"
    [context]="dino_wide dino_context up2_context"
    [up2]="dino12hybrid dino_up2 up2_orientation"
    [up2nir]="up2_nir"
    [up3]="dino_up3 up3_orientation"
    [final_a]="final_up2 final_orientation final_context"
    [final_b]="up4_orientation final_up3 final_up4"
    [p3_0]="pseudo_v3@0/4" [p3_1]="pseudo_v3@1/4" [p3_2]="pseudo_v3@2/4" [p3_3]="pseudo_v3@3/4"
    [p3_all]="pseudo_v3"
    [semi_nir]="semi_v3nir"
    [semi_wide]="semi_v3wide"
    [final_c]="final_semi_v3nir"
    [p4_0]="pseudo_v4_16k@0/3" [p4_1]="pseudo_v4_16k@1/3" [p4_2]="pseudo_v4_16k@2/3"
    [semi_v4]="pseudo_v4_16k semi_v4 final_semi_v4"
    [assemble]="assemble"
)
SEGMENT="${1:-${TRAIN_STAGE:-all}}"
if [ -n "${TRAIN_STAGES:-}" ]; then
    STAGES="$TRAIN_STAGES"
elif [ "$SEGMENT" = "all" ]; then
    STAGES=""
else
    [ -n "${SEGMENTS[$SEGMENT]+set}" ] || die "unknown segment $SEGMENT"
    STAGES="${SEGMENTS[$SEGMENT]}"
fi
stamp_seg="${SEGMENT}${STAGES:+ ($STAGES)}"
want() { [ -z "$STAGES" ] || [[ " $STAGES " == *" $1 "* ]]; }

# Training code is copied next to split.json (the loaders read split.json from their own folder).
# Only the data stage writes it; every other segment checks that it matches the recipe, so
# segments running in parallel never write the same file.
for f in "$RECIPE"/src/*.py; do
    if want data; then
        cmp -s "$f" "$CODE/${f##*/}" || cp "$f" "$CODE/${f##*/}"
    else
        cmp -s "$f" "$CODE/${f##*/}" || die "$CODE/${f##*/} differs from the recipe (run the data segment)"
    fi
done

# Short test: steps per run and pseudo-label tiles per set (larger values give a speed measurement).
SMOKE_STEPS="${SMOKE_STEPS:-20}"
if [ "$SMOKE" = "1" ]; then
    export CANOPY_VAL_LIMIT=8
    PSEUDO_LIMIT=(--limit "${SMOKE_PSEUDO_TILES:-16}")
else
    PSEUDO_LIMIT=()
fi

stamp() { echo "[train.sh] $(date -u +%FT%TZ) $*"; }

# run_train NAME STOP "SAVE_STEPS" train_canopy.py-arguments...
#   STOP: last step to train ("full" = all iterations); SAVE_STEPS: steps whose checkpoint is kept
#   as weights/NAME_s<step>.pt (empty for the all-tile runs, whose last checkpoint NAME.pt is used).
run_train() {
    local name="$1" stop="$2" saves="$3"; shift 3
    want "$name" || return 0
    if [ -f "weights/$name.done" ]; then stamp "$name already finished, skipping"; return; fi
    local extra=() s a prev=""
    for a in "$@"; do   # inputs must be complete: initial weights and pseudo-label sets
        if [ "$prev" = "--resume" ]; then [ -s "$a" ] || die "$name needs $a"; fi
        if [ "$prev" = "--pseudo-root" ]; then [ -f "$a.done" ] || die "$name needs the finished set $a"; fi
        prev="$a"
    done
    if [ "$SMOKE" = "1" ]; then
        for s in $saves; do extra+=(--save-at "$SMOKE_STEPS:weights/${name}_s$s.pt"); done
        extra+=(--iters "$SMOKE_STEPS" --val-every "$SMOKE_STEPS")
    else
        for s in $saves; do extra+=(--save-at "$s:weights/${name}_s$s.pt"); done
        if [ "$stop" != "full" ]; then extra+=(--stop-after "$stop"); fi
    fi
    stamp "start $name"
    rm -f "weights/$name.jsonl"
    python3 "$CODE/train_canopy.py" --out "weights/$name" "$@" --minutes 1000000 "${extra[@]}" \
        2>&1 | tee "logs/$name.log"
    for s in $saves; do test -s "weights/${name}_s$s.pt"; done
    rm -f "weights/$name.last.pt"
    if [ -n "$saves" ]; then rm -f "weights/$name.pt"; fi
    touch "weights/$name.done"
    stamp "end $name"
}

# run_pseudo NAME SCRIPT CONFIG BATCH "TEACHER_WEIGHTS" [extra generator arguments...]
#   Each tile's output depends only on that tile, so shards (NAME@RANK/WORLD, one GPU each) give
#   the same files as one pass. The generator skips tiles whose outputs exist; the whole-set stage
#   therefore only fills in what the shards left and then marks the set finished.
run_pseudo() {
    local name="$1" script="$2" config="$3" batch="$4" teachers="$5"; shift 5
    local tok parts=() t
    if want "$name"; then parts+=("0/1"); fi
    for tok in $STAGES; do
        if [[ "$tok" == "$name@"* ]]; then parts+=("${tok#*@}"); fi
    done
    [ ${#parts[@]} -gt 0 ] || return 0
    if [ -f "$name.done" ]; then stamp "$name already finished, skipping"; return; fi
    for t in $teachers; do [ -s "$t" ] || die "$name needs $t"; done
    for tok in "${parts[@]}"; do
        local rank="${tok%/*}" world="${tok#*/}" tag="$name.${tok%/*}of${tok#*/}"
        if [ -f "$tag.done" ]; then stamp "$tag already finished, skipping"; continue; fi
        stamp "start $tag"
        python3 "$CODE/$script" --config "$RECIPE/configs/$config" --output "$WORK/$name" \
            --rank "$rank" --world "$world" --device 0 --batch "$batch" "${PSEUDO_LIMIT[@]}" "$@" \
            2>&1 | tee -a "logs/$tag.log"
        touch "$tag.done"
        stamp "end $tag"
    done
    if want "$name"; then
        # The set must be complete before any run reads it: matching height and uncertainty maps
        # for every selected unlabelled tile, and no labelled tile.
        local limit=0 prev=""
        for t in "${PSEUDO_LIMIT[@]}" "$@"; do [ "$prev" = "--limit" ] && limit="$t"; prev="$t"; done
        python3 - "$WORK/$name" "$limit" <<'PY'
import sys
from pathlib import Path
root, limit = Path(sys.argv[1]), int(sys.argv[2])
labelled = {p.stem for p in Path('/app/data/train/heights').glob('*.png')}
unlabelled = sum(1 for p in Path('/app/data/train/images').glob('*.tif') if p.stem not in labelled)
want = min(limit, unlabelled) if limit else unlabelled
heights = {p.stem for p in (root / 'heights').glob('*.png')}
uncertainty = {p.stem for p in (root / 'uncertainty').glob('*.png')}
assert heights == uncertainty and not heights & labelled and len(heights) == want, (len(heights), len(uncertainty), want)
print('pseudo-label set complete:', root.name, len(heights), 'tiles', flush=True)
PY
        touch "$name.done"
    fi
}

# ---- data: per-tile statistics, label cache, 900/100 height-stratified split (seed 2026) ----
if want data && [ ! -f data.done ]; then
    stamp "start data"
    (cd "$CODE" && python3 tile_stats.py && python3 prepare_data.py) 2>&1 | tee logs/data.log
    touch data.done
    stamp "end data"
fi
[ -f data.done ] || die "the data stage has not finished"

R34=(--detail resnet34)
# ---- 900-tile runs (the 100-tile holdout is only logged) ----
run_train dino12 5500 "5500" \
    --iters 6000 --batch 12 --blocks 12 --seed 42
run_train dino12hybrid 6500 "6500" \
    --iters 8000 --batch 12 --blocks 12 --seed 44 "${R34[@]}" --encoder-lr 0.00001
run_train dino12_fullres 6000 "6000" --resume weights/dino12_s5500.pt \
    --iters 12000 --batch 12 --blocks 12 --seed 142 --lr 0.00008 --encoder-lr 0.0000025 --fullres --val-every 1000
run_train dino_nir 5000 "5000" --resume weights/dino12_fullres_s6000.pt \
    --iters 8000 --batch 12 --blocks 12 --seed 144 --lr 0.00008 --encoder-lr 0.000003 --fullres --nir --val-every 1000
run_train dino_wide 8000 "8000" \
    --iters 10000 --batch 16 --crop 512 --width 256 --blocks 12 --seed 304 --lr 0.0003 --encoder-lr 0.000008 \
    --fullres "${R34[@]}" --val-every 1000
run_train dino_context 2000 "2000" --resume weights/dino_wide_s8000.pt \
    --iters 6000 --batch 8 --crop 640 --width 256 --blocks 12 --seed 405 --lr 0.00005 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --cls-context --scale-aug 0.04 --val-every 1000
run_train dino_up2 9000 "7000 9000" --resume weights/dino12hybrid_s6500.pt \
    --iters 10000 --batch 8 --crop 384 --blocks 12 --seed 401 --lr 0.0001 --encoder-lr 0.000003 \
    --fullres "${R34[@]}" --input-scale 2 --val-every 1000
run_train dino_up3 5000 "5000" --resume weights/dino_up2_s7000.pt \
    --iters 12000 --batch 12 --crop 256 --blocks 12 --seed 406 --lr 0.00008 --encoder-lr 0.0000025 \
    --fullres "${R34[@]}" --input-scale 3 --val-window 256 --val-every 1000
run_train up2_orientation 3000 "3000" --resume weights/dino_up2_s9000.pt \
    --iters 6000 --batch 12 --crop 384 --blocks 12 --seed 411 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --input-scale 2 --val-window 384 --val-every 1000 --geometry none
run_train up2_context 7000 "7000" --resume weights/dino_context_s2000.pt \
    --iters 10000 --batch 8 --crop 384 --width 256 --blocks 12 --seed 413 --lr 0.00008 --encoder-lr 0.000002 \
    --fullres "${R34[@]}" --cls-context --input-scale 2 --val-window 384 --val-every 1000 --geometry none
run_train up3_orientation 4000 "1000 4000" --resume weights/dino_up3_s5000.pt \
    --iters 5000 --batch 12 --crop 256 --blocks 12 --seed 419 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --input-scale 3 --val-window 256 --val-every 1000 --geometry none
run_train up2_nir 3000 "3000" --resume weights/up2_orientation_s3000.pt \
    --iters 7000 --batch 8 --crop 384 --blocks 12 --seed 421 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --nir --input-scale 2 --val-window 384 --val-every 1000 --geometry none
run_train up4_orientation full "6000" --resume weights/up3_orientation_s4000.pt \
    --iters 6000 --batch 12 --crop 192 --blocks 12 --seed 425 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --input-scale 4 --val-window 192 --val-every 1000 --geometry none

# ---- pseudo-labels v3: four-network teacher on all unlabelled training tiles (unweighted teacher spread) ----
run_pseudo pseudo_v3 generate_pseudo_v3teacher.py teacher_v3.json 8 \
    "weights/up2_orientation_s3000.pt weights/up2_context_s7000.pt weights/dino_context_s2000.pt weights/dino_nir_s5000.pt"

PSEUDO=(--pseudo-weight 1.0 --pseudo-conf-temp 1.5 --pseudo-ground-weight 0.2 --pseudo-cycle --pseudo-strong)
run_train semi_v3wide 7000 "7000" --resume weights/up2_context_s7000.pt \
    --iters 10000 --batch 8 --crop 384 --width 256 --blocks 12 --seed 424 --lr 0.00004 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --cls-context --input-scale 2 --val-window 384 --val-every 1000 --geometry none \
    --pseudo-root "$WORK/pseudo_v3" --pseudo-batch 8 "${PSEUDO[@]}"
run_train semi_v3nir full "11000 12000" --resume weights/up2_nir_s3000.pt \
    --iters 12000 --batch 6 --crop 384 --blocks 12 --seed 427 --lr 0.00004 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --nir --input-scale 2 --val-window 384 --val-every 1000 --geometry none \
    --pseudo-root "$WORK/pseudo_v3" --pseudo-batch 6 "${PSEUDO[@]}"

# ---- pseudo-labels v4: second teacher on 16,384 unlabelled tiles (sample seed 2027) ----
if [ "$SMOKE" = "1" ]; then V4_LIMIT=(); else V4_LIMIT=(--limit 16384); fi
run_pseudo pseudo_v4_16k generate_pseudo.py teacher_v4_compact.json 4 \
    "weights/semi_v3wide_s7000.pt weights/semi_v3nir_s11000.pt weights/up3_orientation_s4000.pt weights/dino_context_s2000.pt" \
    "${V4_LIMIT[@]}"

run_train semi_v4 2000 "2000" --resume weights/semi_v3wide_s7000.pt \
    --iters 8000 --batch 6 --crop 384 --width 256 --blocks 12 --seed 439 --lr 0.00003 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --cls-context --input-scale 2 --val-window 384 --val-every 1000 --geometry none \
    --pseudo-root "$WORK/pseudo_v4_16k" --pseudo-batch 6 "${PSEUDO[@]}"

# ---- all-tile refits (1,000 tiles): the six networks of the final ensemble ----
run_train final_up2 full "" --resume weights/dino_up2_s9000.pt --split all \
    --iters 6000 --batch 12 --crop 384 --blocks 12 --seed 408 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --input-scale 2 --val-window 384 --val-every 1000
run_train final_orientation full "" --resume weights/final_up2.pt --split all \
    --iters 3000 --batch 12 --crop 384 --blocks 12 --seed 417 --lr 0.00005 --encoder-lr 0.0000015 \
    --fullres "${R34[@]}" --input-scale 2 --val-window 384 --val-every 1000 --geometry none
run_train final_context full "" --resume weights/dino_context_s2000.pt --split all \
    --iters 6000 --batch 12 --crop 640 --width 256 --blocks 12 --seed 409 --lr 0.00004 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --cls-context --scale-aug 0.04 --val-every 1000
run_train final_up3 full "" --resume weights/up3_orientation_s1000.pt --split all \
    --iters 4000 --batch 12 --crop 256 --blocks 12 --seed 422 --lr 0.00004 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --input-scale 3 --val-window 256 --val-every 1000 --geometry none
run_train final_up4 full "" --resume weights/up4_orientation_s6000.pt --split all \
    --iters 4000 --batch 12 --crop 192 --blocks 12 --seed 433 --lr 0.00003 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --input-scale 4 --val-window 192 --val-every 1000 --geometry none
run_train final_semi_v3nir full "" --resume weights/semi_v3nir_s12000.pt --split all \
    --iters 4000 --batch 6 --crop 384 --blocks 12 --seed 434 --lr 0.00003 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --nir --input-scale 2 --val-window 384 --val-every 1000 --geometry none \
    --pseudo-root "$WORK/pseudo_v3" --pseudo-batch 6 "${PSEUDO[@]}"
run_train final_semi_v4 full "" --resume weights/semi_v4_s2000.pt --split all \
    --iters 4000 --batch 6 --crop 384 --width 256 --blocks 12 --seed 444 --lr 0.00003 --encoder-lr 0.000001 \
    --fullres "${R34[@]}" --cls-context --input-scale 2 --val-window 384 --val-every 1000 --geometry none \
    --pseudo-root "$WORK/pseudo_v4_16k" --pseudo-batch 6 "${PSEUDO[@]}"

# ---- assemble the inference pipeline (fixed code and ensemble configuration) ----
want assemble || { stamp "segment done: $stamp_seg"; exit 0; }
for n in final_orientation final_context final_up3 final_semi_v4 final_semi_v3nir final_up4; do
    [ -f "weights/$n.done" ] || die "assemble needs $n"
done
MAIN="$OUT/main"
rm -rf "$MAIN.tmp"
mkdir -p "$MAIN.tmp/weights"
cp "$RECIPE"/infer/{run.sh,infer_canopy.py,canopy_model.py,model.py,inference.json} "$MAIN.tmp/"
for n in final_orientation final_context final_up3 final_semi_v4 final_semi_v3nir final_up4; do
    cp "weights/$n.pt" "$MAIN.tmp/weights/$n.pt"
done
chmod +x "$MAIN.tmp/run.sh"
rm -rf "$MAIN"
mv "$MAIN.tmp" "$MAIN"
sha256sum "$MAIN"/weights/*.pt
stamp "pipeline ready in $MAIN"
