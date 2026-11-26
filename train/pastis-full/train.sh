#!/bin/bash
# PASTIS (Sentinel-2 time series, 19 crop classes) semantic segmentation: train every network
# of the final ensemble from the labelled training series and pretrained encoders, one GPU per
# process, fixed seeds, then assemble the inference directory in $OUT/main.
#
# Usage: train.sh [group]      group = all (default, everything in order on one GPU)
#                                    | cache | g1 ... g7 | assemble
# The groups share $WORK and can run as separate single-GPU jobs:
#   cache                 label statistics and feature caches               (no dependency)
#   g1 ... g7             networks; every network is in the same group as     (after cache)
#                         the network it is initialised from
#   assemble              copies code, configuration and the 25 networks     (after g1 ... g7)
# Finished stages leave a marker in $WORK/run/done/ and are skipped when a group is rerun.
#
# Environment:
#   OUT           (required) output root; the inference directory is written to $OUT/main
#   WORK          shared working directory (default: $OUT/work)
#   PASTIS_CACHE  feature cache directory, about 190 GB (default: $WORK/cache; $WORK/smoke_cache in smoke mode)
#   PASTIS_TRAIN  labelled training series (default: /app/data/train)
#   PASTIS_SMOKE=1 pipeline test: 8 series per tile (32 in all), caches for those series only,
#                 20 steps per network; every stage runs the same code as the full run
#   PASTIS_SMOKE_PER_TILE  series per tile in smoke mode (default 8)
#   PASTIS_CUDNN_DETERMINISTIC=0 to allow cuDNN autotuning (default 1: deterministic kernels)
# Inputs: /app/data/train (inputs/S2_*.npy, inputs/metadata.json, labels/*.png),
#         /opt/checkpoints (ImageNet ResNets, DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L).
set -euo pipefail
RECIPE="$(cd "$(dirname "$0")" && pwd)"
: "${OUT:?set OUT}"
WORK="${WORK:-$OUT/work}"
GROUP="${1:-all}"
case "$GROUP" in all|cache|g1|g2|g3|g4|g5|g6|g7|assemble) ;; *) echo "unknown group $GROUP" >&2; exit 2;; esac
want() { [ "$GROUP" = all ] || [ "$GROUP" = "$1" ]; }
SMOKE="${PASTIS_SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then export PASTIS_CACHE="${PASTIS_CACHE:-$WORK/smoke_cache}"; else export PASTIS_CACHE="${PASTIS_CACHE:-$WORK/cache}"; fi
SOURCE_TRAIN="${PASTIS_TRAIN:-/app/data/train}"
export PASTIS_CUDNN_DETERMINISTIC="${PASTIS_CUDNN_DETERMINISTIC:-1}"
export PYTHONHASHSEED=20261124 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=2

# Each group runs its own copy of the code (label statistics live next to it);
# checkpoints, logs and stage markers are shared in $WORK/run.
CODE="$WORK/code/$GROUP"
RUN="$WORK/run"
mkdir -p "$OUT" "$PASTIS_CACHE" "$RUN/weights" "$RUN/logs" "$RUN/done"
rm -rf "$CODE"; mkdir -p "$CODE/experiments"
cp "$RECIPE"/src/*.py "$CODE"/
TIMES="$OUT/stage_times.tsv"

stage() {  # stage <name> <command...>: run from $RUN, log to logs/<name>.log, skip if done
    local name="$1"; shift
    if [ -f "$RUN/done/$name" ]; then echo "[$GROUP] $name already done, skipping" >&2; return; fi
    local t0; t0=$(date +%s)
    echo "[$(date -u +%FT%TZ)] [$GROUP] start $name" >&2
    (cd "$RUN" && "$@") > "$RUN/logs/$name.log" 2>&1 || { echo "stage $name failed; see $RUN/logs/$name.log" >&2; tail -20 "$RUN/logs/$name.log" >&2; exit 1; }
    touch "$RUN/done/$name"
    printf '%s\t%s\t%s\n' "$GROUP" "$name" "$(( $(date +%s) - t0 ))" >> "$TIMES"
    echo "[$(date -u +%FT%TZ)] [$GROUP] done  $name ($(( $(date +%s) - t0 )) s)" >&2
}

train() {  # train <name>: arguments from configs/members.tsv
    local name="$1" args
    args=$(awk -F'\t' -v n="$name" '$1==n {print $2}' "$RECIPE/configs/members.tsv")
    [ -n "$args" ] || { echo "no arguments for $name" >&2; exit 1; }
    local extra="--max-wall-seconds 100000000"
    [ "$SMOKE" = "1" ] && extra="$extra --steps 20 --stop-after 0"
    # shellcheck disable=SC2086
    stage "$name" python3 "$CODE/train_temporal.py" $args $extra
}

bn() {  # bn <name>: batch-normalisation statistics recomputed on all labelled series
    stage "bn_$1" python3 "$CODE/recalibrate_bn.py" "weights/$1.pt" --full --out "weights/$1_bn.pt"
}

swa() {  # swa <name> <late checkpoints...>: weight average
    local name="$1"; shift
    if [ "$SMOKE" = "1" ]; then set -- "weights/$name.pt" "weights/$name.pt" "weights/$name.pt"; fi
    stage "avg_$name" python3 "$CODE/average_weights.py" --out "weights/${name}_swa.pt" "$@"
}

# Training series: all labelled series, or (smoke mode) a small subset made by the cache group.
if [ "$SMOKE" = "1" ]; then
    export PASTIS_TRAIN="$WORK/smoke_train"
    if want cache; then
        stage smoke_subset python3 "$CODE/make_smoke_subset.py" "$SOURCE_TRAIN" "$WORK/smoke_train" "${PASTIS_SMOKE_PER_TILE:-8}"
    fi
    [ -f "$PASTIS_TRAIN/inputs/metadata.json" ] || { echo "smoke subset missing; run the cache group first" >&2; exit 1; }
else
    export PASTIS_TRAIN="$SOURCE_TRAIN"
fi

# Per-series class pixel counts of the training labels (a few seconds; every group makes its own copy).
(cd "$CODE" && python3 make_label_counts.py) > "$RUN/logs/label_counts_$GROUP.log" 2>&1

if want cache; then
    # Seasonal composites and frozen DINOv3 / DINOv2 features of the training series.
    stage cache_season18 python3 "$CODE/cache_season.py" --bins 18 --version 1
    stage cache_season32v2 python3 "$CODE/cache_season.py" --bins 32 --version 2
    stage cache_dino python3 "$CODE/cache_dino.py"
    stage cache_dinomulti python3 "$CODE/cache_dinomulti.py"
    for rank in 0 1 2 3; do stage "cache_dinomulti2_$rank" python3 "$CODE/cache_dinomulti2.py" --rank "$rank" --world 4; done
fi
if [ "$GROUP" != cache ] && [ "$GROUP" != assemble ]; then
    for s in cache_season18 cache_season32v2 cache_dino cache_dinomulti cache_dinomulti2_0 cache_dinomulti2_1 cache_dinomulti2_2 cache_dinomulti2_3; do
        [ -f "$RUN/done/$s" ] || { echo "feature cache stage $s has not finished; run the cache group first" >&2; exit 1; }
    done
fi

if want g1; then
    train pixel_joint_full0
    train joint_lovasz_full0        # initialised from pixel_joint_full0
    train jointdino2_full0          # DINOv2 fusion head on pixel_joint_full0
fi
if want g2; then
    train pixel_joint_full1
    train joint_lovasz_full1        # initialised from pixel_joint_full1
    train dino_full0
fi
if want g3; then
    train preutae34_full0; bn preutae34_full0
    train utae_full1; swa utae_full1 weights/utae_full1_s6000.pt weights/utae_full1_s8000.pt weights/utae_full1.pt
    train utae_full2; swa utae_full2 weights/utae_full2_s6000.pt weights/utae_full2_s8000.pt weights/utae_full2_s10000.pt
    train smallseason_full0
fi
if want g4; then
    train preutae_full0; bn preutae_full0
    train compact_full0
fi
if want g5; then
    train pixel_full1
    train pixel_full0
    train pixelmultidino_full0      # DINOv3 fusion head on pixel_full0
    train tcn_full0
fi
if want g6; then
    train pixel_joint_full3
    train joint_lovasz_full3        # initialised from pixel_joint_full3
    train jointdino2_full1          # DINOv2 fusion head on pixel_joint_full3
    train pixel_joint_full2
    train joint_lovasz_full2        # initialised from pixel_joint_full2
    train pixel_joint_all_full0
fi
if want g7; then
    train preutae50_full0; bn preutae50_full0
    train preutae50_full1; bn preutae50_full1
    train utae_full3
fi

want assemble || exit 0
# Inference directory: inference code, ensemble configuration and the 25 networks it uses.
rm -rf "$OUT/main.tmp"; mkdir -p "$OUT/main.tmp/weights"
cp "$RECIPE"/infer/* "$OUT/main.tmp"/
chmod +x "$OUT/main.tmp/run.sh"
(cd "$RUN" && python3 - "$OUT/main.tmp" <<'PY'
import json,shutil,sys
from pathlib import Path
dst=Path(sys.argv[1]);cfg=json.load(open(dst/'ensemble.json'))
paths=sorted({m['path'] for m in cfg['models']})
missing=[p for p in paths if not Path(p).exists()]
if missing:sys.exit('missing networks: '+' '.join(missing))
for p in paths:shutil.copy2(p,dst/p)
print(len(paths),'networks copied')
PY
)
rm -rf "$OUT/main"; mv "$OUT/main.tmp" "$OUT/main"
sha256sum "$OUT"/main/weights/*.pt
echo "inference directory: $OUT/main" >&2
