#!/bin/bash
# LaSeRS (full labels): train every learned component of the pipeline on one GPU, stage by stage
# in dependency order, then assemble the pipeline in $OUT/main.
#
#   01 prepare             local train/holdout split of the training queries (500 image groups held out)
#   01b repair_boxes       keep only well-formed boxes in the derived query records; a target left
#                          without one gets its label-mask bounding box (one target is affected)
#   02 seg_v1              DINOv3-SAT ViT-L/16 + ResNet-18 category segmenter, 28 epochs     -> seg_768_final.pt
#   03 qwen_v1             Qwen3-VL-4B LoRA grounder, 768 px, first 500 steps
#   04 qwen_v2             4B, continued from 03, epoch 1 of 3
#   05 sam_v2              SAM 2.1-L decoder + category embedding, epoch 4 of 5           -> sam_decoder_v2.pt
#   06 qwen8_v1            Qwen3-VL-8B LoRA grounder, first 500 steps
#   07 qwen4_hi_v1         4B from 04, 1024 px upscaled, epoch 1 of 2
#   08 qwen8_v2            8B from 06, epoch 1 of 3
#   09 sam_full_v1         SAM from 05 with the image encoder tuned, 3 epochs             -> sam_full_completed_v1.pt
#   10 qwen4_categories_v1 4B from 07, categories-first targets; steps 500 and 1500     -> qwen4_categories_step500/1500
#   11 qwen8_hi_visual_v1  8B from 08, 1024 px, vision tower tuned, epoch 1 of 2        -> qwen8_hi_visual_v1_ep1
#   12 crop_dinov2_v1      DINOv2-L crop classifier for fine categories, epoch 23 of 35  -> crop_dinov2_final.pt
#   13 qwen4_all_v1        4B from 10 (step 1500), all training queries, 1 epoch          -> qwen4_all_v1_ep1
#   14 crop_dinov2_all     crop classifier from 12, all data, 8 epochs                    -> crop_dinov2_all_final.pt
#   15 sam_all_v1          SAM from 09, all data, 1 epoch                                 -> sam_all_final.pt
#   16 seg_all_v1          segmenter from 02, all data, 5 epochs                          -> seg_all_final.pt
#   17 qwen8_all_v1        8B from 11, all data, 1 epoch                                  -> qwen8_all_v1_ep1
#   18 prior_sam_v1        SAM from 09 prompted with the 02 mask prior, epoch 1 of 3      -> prior_sam_ep1.pt
#   19 prior_sam_all_v1    from 18 with 15 / 16 as base and prior, all data, 1 epoch      -> prior_sam_all_final.pt
#   20 qwen4_early_all_v1  4B from 10 (step 500), all data, 1 epoch                       -> qwen4_early_all_v1_ep1
#   21 query_kind          TF-IDF + logistic-regression router (explicit / implicit query) -> query_kind.joblib
#
# Stage table: configs/stages.tsv. Each stage copies its own scripts (stages/<stage>/*.py)
# into a private directory
# /app/methods/main/code/<stage>/ whose artifacts/ links to the shared /app/methods/main/artifacts,
# and runs from /app/methods/main, so the command lines in stages.tsv use fixed paths.
# /app/methods/main must be $WORK/main (for example a symbolic link): finished stages survive across jobs and a
# rerun skips them ($WORK/done/<stage>).
#
# TRAIN_STAGE (configs/parts.json) splits the run into one-GPU jobs that share WORK:
#   all (or unset)  every stage, then assemble $OUT/main
#   <part>          only that part's stages, no assembly; stops with an error if a stage it reads
#                   (configs/parts.json stage_needs) is not finished
#   assemble        only assemble $OUT/main; stops with an error unless every stage is finished
# Parts never write the same file: each stage writes artifacts under its own names, and only the
# prep part writes the shared split files that every other part reads.
# Environment: OUT, WORK; SMOKE_TEST=1 for a short end-to-end test.
set -euo pipefail
RECIPE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:?set OUT}"
WORK="${WORK:?set WORK}"
SMOKE="${SMOKE_TEST:-0}"
M=/app/methods/main
A=$M/artifacts
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$A" "$M/logs" "$WORK/done" "$OUT"
if [ "$SMOKE" = 1 ] && [ ! -f "$WORK/done/.smoke" ]; then
    if ls "$WORK/done"/[0-9]* >/dev/null 2>&1; then echo "[train.sh] $WORK holds a full run; use a new run-id for smoke tests"; exit 2; fi
    touch "$WORK/done/.smoke"
fi
if [ "$SMOKE" != 1 ] && [ -f "$WORK/done/.smoke" ]; then
    echo "[train.sh] $WORK holds a smoke run; use a new run-id"; exit 2
fi
PART="${TRAIN_STAGE:-all}"
case "$PART" in
    assemble) RUN=() ;;
    *) list=$(python3 "$RECIPE/tools/parts.py" stages "$PART") || exit 2
       mapfile -t RUN <<< "$list" ;;
esac
if [ "$PART" != all ] && [ "$PART" != assemble ]; then
    missing=()
    ext=$(python3 "$RECIPE/tools/parts.py" external "$PART") || exit 2
    while read -r s; do [ -z "$s" ] || [ -f "$WORK/done/$s" ] || missing+=("$s"); done <<< "$ext"
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "[train.sh] part $PART needs unfinished stages: ${missing[*]}"; exit 3
    fi
fi
echo "[train.sh] part $PART: ${RUN[*]:-assembly only}"
cd "$M"

take() {  # copy artifacts/<src> to artifacts/<dst> (file or directory), replacing dst
    rm -rf "${A:?}/$2"
    cp -a "$A/$1" "$A/$2"
}

while IFS=$'\t' read -r -u 3 stage omp stop cmd takes; do
    [[ -z "$stage" || "$stage" == \#* ]] && continue
    [[ " ${RUN[*]:-} " == *" $stage "* ]] || continue
    if [ -f "$WORK/done/$stage" ]; then
        echo "[train.sh] $stage already finished, skipping"; continue
    fi
    while read -r need; do
        [ -z "$need" ] || [ -f "$WORK/done/$need" ] || { echo "[train.sh] $stage needs $need, which is not finished"; exit 3; }
    done < <(python3 "$RECIPE/tools/parts.py" needs "$stage")
    echo "[train.sh] $(date -u +%FT%TZ) start $stage"
    code="$M/code/$stage"
    rm -rf "$code"
    mkdir -p "$code"
    cp "$RECIPE/stages/$stage/"*.py "$code/"
    ln -s "$A" "$code/artifacts"
    ln -s "$M/logs" "$code/logs"
    stop_args=()
    [ "$stop" != - ] && read -r -a stop_args <<< "$stop"
    read -r -a cmd_args <<< "$cmd"
    cmd_args[0]="$code/${cmd_args[0]}"
    (
        [ "$omp" != - ] && export OMP_NUM_THREADS="$omp"
        python3 -u "$RECIPE/tools/stage_run.py" "${stop_args[@]}" -- "${cmd_args[@]}"
    ) 2>&1 | tee "$M/logs/$stage.log"
    if [ "$takes" != - ]; then
        IFS=';' read -r -a pairs <<< "$takes"
        for p in "${pairs[@]}"; do take "${p%%>*}" "${p##*>}"; done
    fi
    touch "$WORK/done/$stage"
    echo "[train.sh] $(date -u +%FT%TZ) end $stage"
done 3< "$RECIPE/configs/stages.tsv"

if [ "$PART" != all ] && [ "$PART" != assemble ]; then
    echo "[train.sh] $(date -u +%FT%TZ) part $PART finished"; exit 0
fi
missing=()
while read -r s; do [ -f "$WORK/done/$s" ] || missing+=("$s"); done < <(python3 "$RECIPE/tools/parts.py" stages all)
if [ "${#missing[@]}" -gt 0 ]; then
    echo "[train.sh] cannot assemble: unfinished stages ${missing[*]}"; exit 3
fi

# Assemble the pipeline: inference code and configuration from infer/, and the artifacts
# the configuration names.
MAIN="$OUT/main"
rm -rf "$MAIN.tmp"
mkdir -p "$MAIN.tmp/artifacts"
cp "$RECIPE"/infer/*.py "$RECIPE/infer/run.sh" "$RECIPE/infer/config.json" "$MAIN.tmp/"
while read -r f; do
    [[ -z "$f" || "$f" == \#* ]] && continue
    cp -a "$A/$f" "$MAIN.tmp/artifacts/$f"
done < "$RECIPE/configs/pipeline_artifacts.txt"
chmod +x "$MAIN.tmp/run.sh"
rm -rf "$MAIN"
mv "$MAIN.tmp" "$MAIN"
du -sh "$MAIN"
echo "[train.sh] $(date -u +%FT%TZ) pipeline ready in $MAIN"
