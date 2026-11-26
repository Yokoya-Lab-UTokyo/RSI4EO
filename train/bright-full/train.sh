#!/bin/bash
# BRIGHT optical/SAR building-damage segmentation, full-label setting.
# Trains every network of the final ensemble from the supplied training pairs and
# pretrained encoders on ONE GPU, then assembles the inference pipeline in $OUT/main.
#
# Layout inside the container: /app/cache and /app/methods/main are
# persistent work directories; every stage runs with cwd /app/methods/main, so the
# relative paths used by the stage scripts (weights/, logs/, train_meta*.json) are kept.
# Finished stages leave a marker in .done/ and are skipped when the script is re-run.
#
# Optional argument (or TRAIN_STAGE): a group of stages, so that independent chains can run as
# separate single-GPU jobs sharing one work directory. Groups and what they need first:
#   prep                                    data preparation
#   geo      (prep)                         base, geo
#   swin     (prep)                         swin, swin_all
#   vmamba   (prep)                         vmamba
#   dino2    (prep)                         dino2, r101
#   dual     (geo)                          dual
#   side     (geo)                          geo_all, region
#   hybrid   (swin, vmamba)                 hybrid, specialist
#   final    (dual, side, dino2, hybrid)    region_sar, then assembles $OUT/main
#   all      (default)                      everything in this order
#
# SMOKE_TEST=1 runs every training for SMOKE_TEST_STEPS optimizer steps (default 30, enough to
# time a step from the logs/<run>.jsonl entries at steps 1 and 25) as a check of the whole chain.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
OUT=${OUT:?OUT must be set}
SMOKE=${SMOKE_TEST:-0}
SMOKE_STEPS=${SMOKE_TEST_STEPS:-30}
GROUP=${1:-${TRAIN_STAGE:-all}}
case "$GROUP" in all|prep|geo|swin|vmamba|dino2|dual|side|hybrid|final) ;; *) echo "unknown group $GROUP"; exit 2;; esac
export TRAIN_SEED=${TRAIN_SEED:-20261124}
export PYTHONPATH="$RECIPE/common${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRAIN_WORLD=4                 # 4 data-parallel processes, run in turn on one GPU
export TRAIN_WORKERS=${TRAIN_WORKERS:-16}
S="$RECIPE/stages"
mkdir -p /app/methods/main /app/cache
cd /app/methods/main
mkdir -p weights/archive logs .done

log() { echo "[$(date -u +%FT%TZ)] $*"; }
done_or_run() {           # done_or_run <stage name> <command...>
  local name=$1; shift
  if [ -e ".done/$name" ]; then log "skip $name (done)"; return 0; fi
  log "start $name"
  "$@"
  touch ".done/$name"; log "done $name"
}
step_of() { if [ "$SMOKE" = 1 ]; then echo "$SMOKE_STEPS"; else echo "$1"; fi; }
want() { [ "$GROUP" = all ] || [ "$GROUP" = "$1" ]; }
need() {                  # need <stage...>: stop unless these stages finished (in an earlier job)
  local s; for s in "$@"; do [ -e ".done/$s" ] || { echo "group $GROUP needs stage $s, which has not finished"; exit 3; }; done
}

# train <stage dir> <script> <out> <stop step> <kept steps> -- <arguments>
train() {
  local stage=$1 script=$2 out=$3 stop=$4 keep=$5; shift 6
  local extra=()
  if [ "$SMOKE" = 1 ]; then stop=$SMOKE_STEPS; keep=$SMOKE_STEPS; extra=(--val-every "$SMOKE_STEPS"); fi
  rm -f "weights/${out}_last.pt" "weights/${out}_best.pt" "logs/${out}.jsonl"
  TRAIN_STOP_STEP=$stop TRAIN_KEEP_STEPS=$keep \
    python3 "$S/$stage/$script" "$@" "${extra[@]}" 2>&1 | tee "logs/${out}.console.log"
}
keep() {                  # keep <out> <step> <final name>
  cp "weights/archive/${1}_$(step_of "$2").pt" "weights/$3.tmp" && mv "weights/$3.tmp" "weights/$3"
}

# ---------------------------------------------------------------- data
data_cache()   { python3 "$S/../tools/prepare.py" > logs/prepare.log 2>&1; tail -3 logs/prepare.log; }
data_geo()     { python3 "$S/../tools/prepare_geo.py" > logs/prepare_geo.log 2>&1; tail -2 logs/prepare_geo.log; }
data_objects() { OPENBLAS_NUM_THREADS=1 python3 "$S/r1_region/prepare_objects.py" > logs/objects_prepare.log 2>&1; cat logs/objects_prepare.log; }
data_subset()  { python3 "$S/../tools/subset_events.py"; }

# ---------------------------------------------------------------- R34 + satellite DINOv3
st_base() {
  train s01_base train_net.py dino_a 3000 3000 -- --out dino_a --steps 12000 --batch 8 --crop 512 --workers 6 --lr 0.0007 --dino 1 --kind r34 --train-dino 6 --seed 42 --val-every 1000 --max-seconds 13500 --meta train_meta.json
  keep dino_a 3000 checked_initial.pt
}
st_geo() {
  train s02_geo train_net.py dino_geo 6000 2000,6000 -- --out dino_geo --steps 24000 --batch 8 --crop 640 --workers 6 --lr 0.0003 --dino 1 --kind r34 --train-dino 24 --seed 314 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --init weights/checked_initial.pt
  keep dino_geo 2000 checked_geo.pt
  keep dino_geo 6000 checked_geo_late.pt
}
st_geo_all() {
  local n=10000; [ "$SMOKE" = 1 ] && n=20
  python3 "$S/s03_geo_swin/pretrain_region.py" --base weights/checked_geo.pt --out weights/geo_all_init.pt --geo-min .5 --jitter .04 --all-data --steps $n 2>&1 | tee logs/geo_all_init.log
  train s03_geo_swin train_net.py geo_all 4000 4000 -- --out geo_all --steps 8000 --batch 8 --crop 640 --workers 6 --lr 0.00015 --dino 1 --kind r34 --train-dino 12 --all-data --seed 917 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --init weights/geo_all_init.pt --geo-min 0.5 --geo-prior --geo-strength 0.5 --prior-width 128
  keep geo_all 4000 checked_all4k.pt
}

# ---------------------------------------------------------------- Swin
st_swin() {
  train s03_geo_swin train_net.py swin_norm 6000 4000,6000 -- --out swin_norm --steps 16000 --batch 8 --crop 640 --workers 6 --lr 0.0006 --dino 1 --kind swin --train-dino 12 --seed 177 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --sar-norm --geo-min 0.25 --geo-prior --geo-strength 0.75 --prior-width 128
  keep swin_norm 4000 checked_swin4k.pt
  python3 "$S/s03_geo_swin/average_weights.py" weights/checked_swin4k.pt "weights/archive/swin_norm_$(step_of 6000).pt" --out weights/checked_swin_swa.pt
}
st_swin_all() {
  train s07_swin_all train_net.py swin_all 2000 2000 -- --out swin_all --steps 5000 --batch 8 --crop 640 --workers 5 --lr 0.00012 --dino 1 --kind swin --train-dino 24 --all-data --seed 839 --val-every 1000 --max-seconds 13500 --meta train_meta_geo.json --geo --init weights/checked_swin_swa.pt --sar-norm --geo-min 0.25 --geo-prior --geo-strength 0.75 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 0 --damage-weight 0.3 --sar-dino-lr-mult 0.15 --dino-version 3 --global-dice --preserve-coverage
  keep swin_all 2000 checked_swin_all2k.pt
}

# ---------------------------------------------------------------- VMamba
st_vmamba() {
  train s04_vmamba train_net.py vmamba_iou 8000 8000 -- --out vmamba_iou --steps 14000 --batch 8 --crop 512 --workers 6 --lr 0.0005 --dino 1 --kind vmamba --train-dino 6 --seed 2718 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --sar-norm --geo-min 0.25 --geo-prior --geo-strength 0.5 --prior-width 128 --lovasz 0.6 --dice-weight 0.3
  keep vmamba_iou 8000 checked_mamba8k.pt
}

# ---------------------------------------------------------------- optical + SAR DINOv3
st_dual() {
  ( cd /app/methods/main && python3 "$S/s05_dual_init/make_dual_init.py" ) 2>&1 | tee logs/dual_dino_init.log
  train s05_dual train_net.py dual_dino 4000 4000 -- --out dual_dino --steps 8000 --batch 8 --crop 512 --workers 5 --lr 0.0003 --dino 1 --kind r34 --train-dino 6 --all-data --seed 439 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --init weights/dual_dino_init.pt --sar-norm --geo-min 0.5 --geo-strength 1.0 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 12 --damage-weight 0.5 --sar-dino-lr-mult 0.15 --dino-version 3
  keep dual_dino 4000 checked_dual4k.pt
}

# ---------------------------------------------------------------- DINOv2 + ResNet50 -> ResNet101
st_dino2() {
  train s06_dino2 train_net.py dino2_r50 4000 4000 -- --out dino2_r50 --steps 12000 --batch 8 --crop 640 --workers 5 --lr 0.0005 --dino 1 --kind r50 --train-dino 12 --all-data --seed 639 --val-every 2000 --max-seconds 13500 --meta train_meta_geo.json --geo --sar-norm --geo-min 0.5 --geo-prior --geo-strength 0.5 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 0 --damage-weight 0.3 --sar-dino-lr-mult 0.15 --dino-version 2 --global-dice
  keep dino2_r50 4000 checked_dino2_4k.pt
}
st_r101() {
  python3 "$S/s08_hybrid/make_r101_init.py" 2>&1 | tee logs/r101_dino2_init.log
  train s08_hybrid train_net.py r101_dino2 2000 2000 -- --out r101_dino2 --steps 4000 --batch 6 --crop 640 --workers 5 --lr 0.00015 --dino 1 --kind r101 --train-dino 6 --all-data --seed 2139 --val-every 1000 --max-seconds 10000 --meta train_meta_geo.json --geo --init weights/r101_dino2_init.pt --sar-norm --geo-min 0.5 --geo-prior --geo-strength 0.5 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 0 --damage-weight 0.3 --sar-dino-lr-mult 0.15 --dino-version 2 --global-dice --preserve-coverage --average-bn
  keep r101_dino2 2000 checked_r101_dino2_2k.pt
}

# ---------------------------------------------------------------- Swin optical + VMamba SAR, and the event specialist
st_hybrid() {
  python3 "$S/s08_hybrid/make_hybrid_init.py" 2>&1 | tee logs/hybrid_swinbase_init.log
  train s08_hybrid train_net.py hybrid_swinbase 2000 2000 -- --out hybrid_swinbase --steps 4000 --batch 8 --crop 640 --workers 5 --lr 0.0003 --dino 1 --kind swin --train-dino 6 --sar-kind vmamba --all-data --seed 2039 --val-every 1000 --max-seconds 13500 --meta train_meta_geo.json --geo --init weights/hybrid_swinbase_init.pt --sar-norm --geo-min 0.25 --geo-prior --geo-strength 0.75 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 0 --damage-weight 0.3 --sar-dino-lr-mult 0.15 --dino-version 3 --global-dice --preserve-coverage --average-bn
  keep hybrid_swinbase 2000 checked_hybridswin2k.pt
}
st_specialist() {
  [ "$SMOKE" = 1 ] && cp "weights/archive/hybrid_swinbase_$SMOKE_STEPS.pt" weights/archive/hybrid_swinbase_2000.pt
  train s08_hybrid train_net.py damage_regions 1500 1500 -- --out damage_regions --steps 2500 --batch 8 --crop 640 --workers 4 --lr 8e-05 --dino 1 --kind swin --train-dino 6 --sar-kind vmamba --all-data --seed 2339 --val-every 500 --max-seconds 10000 --meta train_meta_damage_regions.json --geo --init weights/archive/hybrid_swinbase_2000.pt --sar-norm --geo-min 0.25 --geo-prior --geo-strength 0.75 --prior-width 128 --lovasz 0.4 --dice-weight 0.4 --sar-dino 0 --damage-weight 0.3 --sar-dino-lr-mult 0.15 --dino-version 3 --global-dice --preserve-coverage --average-bn
  keep damage_regions 1500 checked_damage_regions1500.pt
}

# ---------------------------------------------------------------- region classifiers
st_region() {
  python3 "$S/r1_region/make_region_init.py" 2>&1 | tee logs/roi_fusion_init.log
  train r1_region train_roi.py roi_fusion 2000 2000 -- --out roi_fusion --steps 8000 --batch 32 --workers 4 --size 256 --lr 0.0004 --seed 82 --train-dino 6 --resume weights/roi_fusion_init.pt --val-every 1000 --max-seconds 13200
  [ "$SMOKE" = 1 ] && cp "weights/archive/roi_fusion_$SMOKE_STEPS.pt" weights/archive/roi_fusion_2000.pt
  train r2_region_all train_roi.py roi_all 3000 3000 -- --out roi_all --steps 3000 --batch 32 --workers 5 --size 256 --lr 5e-05 --seed 1539 --train-dino 6 --all-data --resume weights/archive/roi_fusion_2000.pt --val-every 1000 --max-seconds 13200 --area-power 0.5 --max-area-weight 4.0 --dice-weight 0.0 --mix-ground-truth 0.35
  keep roi_all 3000 checked_roi_all3k.pt
}
st_region_sar() {
  python3 "$S/r3_region_sar/prepare_roi_radar.py"
  train r3_region_sar train_roi.py roi_radar 1500 1000,1500 -- --out roi_radar --steps 2500 --batch 24 --workers 4 --size 256 --lr 8e-05 --seed 2539 --train-dino 6 --all-data --resume weights/roi_radar_init.pt --val-every 500 --max-seconds 9000 --area-power 0.5 --max-area-weight 4.0 --dice-weight 0.0 --mix-ground-truth 0.35
  local a b; a=weights/archive/roi_radar_$(step_of 1000).pt; b=weights/archive/roi_radar_$(step_of 1500).pt
  python3 "$S/r3_region_sar/blend_bn.py" "$b" weights/checked_roi_radar1500_bn.pt "$a" "$b"
}

# ---------------------------------------------------------------- run the requested group(s)
if want prep; then
  done_or_run data_cache   data_cache
  done_or_run data_geo     data_geo
  done_or_run data_objects data_objects
  done_or_run data_subset  data_subset
fi
if want geo; then need data_cache data_geo; done_or_run base st_base; done_or_run geo st_geo; fi
if want swin; then need data_cache data_geo; done_or_run swin st_swin; done_or_run swin_all st_swin_all; fi
if want vmamba; then need data_cache data_geo; done_or_run vmamba st_vmamba; fi
if want dino2; then need data_cache data_geo; done_or_run dino2 st_dino2; done_or_run r101 st_r101; fi
if want dual; then need geo; done_or_run dual st_dual; fi
if want side; then need geo data_objects; done_or_run geo_all st_geo_all; done_or_run region st_region; fi
if want hybrid; then need swin_all vmamba data_subset; done_or_run hybrid st_hybrid; done_or_run specialist st_specialist; fi
if want final; then need dual region; done_or_run region_sar st_region_sar; fi

# ---------------------------------------------------------------- assemble the inference pipeline
want final || exit 0
need geo geo_all swin_all vmamba dual r101 hybrid specialist region region_sar
log "assemble $OUT/main"
rm -rf "$OUT/main.tmp"; mkdir -p "$OUT/main.tmp/weights"
cp "$RECIPE"/infer/* "$OUT/main.tmp/"
cp geo_stats.json "$OUT/main.tmp/"
for w in checked_geo checked_geo_late checked_all4k checked_swin_all2k checked_mamba8k checked_dual4k \
         checked_r101_dino2_2k checked_hybridswin2k checked_damage_regions1500 checked_roi_radar1500_bn checked_roi_all3k; do
  ln "weights/$w.pt" "$OUT/main.tmp/weights/$w.pt" 2>/dev/null || cp "weights/$w.pt" "$OUT/main.tmp/weights/$w.pt"
done
chmod +x "$OUT/main.tmp/run.sh"
rm -rf "$OUT/main"; mv "$OUT/main.tmp" "$OUT/main"
log "pipeline ready: $OUT/main"
