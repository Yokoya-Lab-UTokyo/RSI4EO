#!/bin/bash
# HRSID ship instance segmentation from 36 annotated SAR images plus the unlabeled
# image pool: five rounds of self-training (teacher inference -> pseudo masks ->
# students), ending with the inference pipeline in $OUT/main. Every training run uses one GPU.
#
#   bash train.sh [GROUP]                # GROUP from $1 or TRAIN_STAGE; default all
#   SMOKE_TEST=1 bash train.sh [GROUP]  # every stage with a few steps on a few unlabeled images
#
# Groups (independent chains, so that they can run as separate single-GPU jobs sharing one
# WORK directory; each checks that the stages it reads have finished, else exits with 3):
#   prep                         first
#   dino1, det1, seg1            after prep
#   round2                       after dino1 det1 seg1
#   round3                       after dino1 det1 seg1
#   det2                         after det1 round2
#   round4                       after round2
#   teacher5                     after round3 round4
#   final                        after teacher5 det2; assembles $OUT/main (checks all 51 stages before assembling)
# An unknown group exits with 2.
#
# Environment (set by the runner; defaults in brackets):
#   RECIPE  this directory (read only)        [directory of this script]
#   WORK    persistent scratch space          [$RECIPE/../../work/hrsid-few]
#   OUT     main/ is assembled here           [$WORK/out]
#   TRAIN_SEED                 seed for scripts without a recorded one [20261124]
#   CUDNN_DETERMINISTIC  1 = cudnn.deterministic, no benchmark   [1]
#   DETERMINISTIC_ALGOS            1 = torch.use_deterministic_algorithms(warn_only) [0]
#   TRAIN_TIME_CAP            wall-clock cap of one training run       [4h]
#   SMOKE_TEST_STEPS          training steps per run in smoke mode     [300]
#   SMOKE_TEST_IMAGES         unlabeled images in smoke mode           [8]
# Inputs: /app/data/train/{images,annotations.json}, /app/data/unlabeled/images and the
# base weights under /opt/checkpoints. Every stage runs the module revisions listed for
# it in configs/stage_code.tsv (copied from history/ into $WORK/<mode>/code/<stage>).
# Finished stages leave a marker in $WORK/<mode>/done and are skipped on a rerun.
set -euo pipefail

GROUP=${1:-${TRAIN_STAGE:-all}}
case "$GROUP" in all|prep|dino1|det1|seg1|round2|round3|det2|round4|teacher5|final) ;;
  *) echo "unknown group $GROUP"; exit 2 ;;
esac

RECIPE="${RECIPE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SMOKE="${SMOKE_TEST:-0}"
if [ "$SMOKE" = 1 ]; then MODE=smoke; else MODE=run; fi
WORK="${WORK:-$RECIPE/../../work/hrsid-few}"
OUT="${OUT:-$WORK/out}"
mkdir -p "$WORK/$MODE" "$OUT"
R="$(cd "$WORK/$MODE" && pwd)"; OUT="$(cd "$OUT" && pwd)"
mkdir -p "$R/weights" "$R/experiments" "$R/logs" "$R/code" "$R/done"
cd "$R"

export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export TRAIN_SEED="${TRAIN_SEED:-20261124}"
export CUDNN_DETERMINISTIC="${CUDNN_DETERMINISTIC:-1}"
export DETERMINISTIC_ALGOS="${DETERMINISTIC_ALGOS:-0}"
CAP="${TRAIN_TIME_CAP:-4h}"
PY=python3
TRAIN_IMG=/app/data/train/images
UNL=/app/data/unlabeled/images
# 300 steps give at least three logged points (every 50 or 100 steps) to read the step time from
SMOKE_ITERS="${SMOKE_TEST_STEPS:-300}"
if [ "$SMOKE" = 1 ]; then
  UNL="$R/unlabeled_subset"
  if [ ! -d "$UNL" ]; then
    tmp="$UNL.tmp.$$"; mkdir -p "$tmp"
    find /app/data/unlabeled/images -maxdepth 1 -name '*.jpg' | sort | awk -v n="${SMOKE_TEST_IMAGES:-8}" 'NR<=n' |   # awk reads all input: no SIGPIPE under pipefail
      while read -r f; do ln -s "$f" "$tmp/"; done
    mv -T "$tmp" "$UNL" 2>/dev/null || rm -rf "$tmp"   # another group may have made it first
  fi
fi

log() { echo "[$(date -u +%FT%TZ)] $*"; }
want() { [ "$GROUP" = all ] || [ "$GROUP" = "$1" ]; }
# need STAGE...: stop (exit 3) unless these stages have finished, e.g. in an earlier job
need() {
  local s; for s in "$@"; do [ -e "done/$s" ] || { echo "group $GROUP needs stage $s, which has not finished"; exit 3; }; done
}
# codedir STAGE: the module revisions of STAGE under their module names; prints the dir.
codedir() {
  local d="$R/code/$1" spec item
  rm -rf "$d"; mkdir -p "$d"
  spec=$(awk -F'\t' -v s="$1" '$1==s {print $2}' "$RECIPE/configs/stage_code.tsv")
  [ -n "$spec" ] || { echo "no code revisions for stage $1" >&2; return 1; }
  for item in $spec; do cp "$RECIPE/history/${item%%=*}/${item#*=}.py" "$d/${item%%=*}.py"; done
  echo "$d"
}

# stage NAME FUNC ARGS...: run FUNC once with the code of NAME in $CODE; log to logs/NAME.log.
stage() {
  local name=$1; shift
  if [ -f "done/$name" ]; then log "skip $name (done)"; return 0; fi
  log "start $name"
  local t0=$SECONDS
  CODE=$(codedir "$name")
  # subshell outside any if / || so that set -e stops a multi-command stage at its first error
  local rc
  set +e
  ( set -e; "$@" ) > "logs/$name.log" 2>&1
  rc=$?
  set -e
  if [ $rc -ne 0 ]; then
    log "FAILED $name (exit $rc); last lines of logs/$name.log:"; tail -n 30 "logs/$name.log"; exit 1
  fi
  printf '%s\t%s\n' "$name" "$((SECONDS - t0))" >> logs/seconds.tsv
  touch "done/$name"
  log "done $name in $((SECONDS - t0)) s"
}

# py SCRIPT ARGS...: run SCRIPT of the current stage under the seeding wrapper.
py() { local s=$1; shift; OMP_NUM_THREADS="${OMP:-4}" $PY "$RECIPE/tools/run_seeded.py" "$CODE/$s" "$@"; }

# train SCRIPT "NEEDED CHECKPOINTS" ARGS...: one training run (with --out) under the cap.
# Smoke mode shortens --iters / --save-every and copies the last checkpoint to the
# names that later stages read.
train() {
  local s=$1 needs=$2; shift 2
  local a=("$@") out="" i
  for i in "${!a[@]}"; do [ "${a[$i]}" = --out ] && out=${a[$((i + 1))]}; done
  [ -n "$out" ] || { echo "train: --out missing" >&2; return 1; }
  if [ "$SMOKE" = 1 ]; then
    for i in "${!a[@]}"; do case "${a[$i]}" in --iters|--save-every) a[$((i + 1))]=$SMOKE_ITERS ;; esac; done
  fi
  OMP_NUM_THREADS=4 timeout --signal=TERM --kill-after=60 "$CAP" \
    $PY "$RECIPE/tools/run_seeded.py" "$CODE/$s" "${a[@]}"
  for f in $needs; do
    if [ "$SMOKE" = 1 ] && [ ! -s "weights/$f" ]; then cp "$out" "weights/$f"; fi
    [ -s "weights/$f" ] || { echo "missing weights/$f" >&2; return 1; }
  done
}

# teacher SCRIPT OUTPUT OPTIONS_JSON: teacher inference on the unlabeled pool; the four
# four shards are processed one after another on this GPU.
teacher() {
  local s=$1 out=$2 opts
  mapfile -t opts < <($PY "$RECIPE/tools/cfg_args.py" "$3")
  for shard in 0 1 2 3; do
    OMP=3 py "$s" --input "$UNL" --output "$out" --shard $shard --shards 4 "${opts[@]}"
  done
}

########## stage helpers (used by the groups below)
det_dino_stage() {
  $PY "$RECIPE/tools/make_dino_init.py" weights/det_r50_s5000.pt weights/det_dino_init.pt
  train train_det.py "det_dino_s8000.pt" --arch dino --resume weights/det_dino_init.pt --iters 8000 --batch 8 \
    --size 640 --lr .003 --native-prob .5 --out weights/det_dino.pt --save-every 2000
}
average_r1() {
  py average_weights.py --out weights/det_pseudo1_avg.pt weights/det_pseudo1_s9000.pt \
    weights/det_pseudo1_s12000.pt weights/det_pseudo1_s15000.pt
  py average_weights.py --out weights/refine_pseudo1_avg.pt weights/refine_pseudo1_s6000.pt \
    weights/refine_pseudo1_s8000.pt weights/refine_pseudo1_s10000.pt
}
# unfused DIR: overlap_fuse.py rewrites the teacher predictions in DIR in place, which is not idempotent.
# The build stage keeps the unfused predictions in DIR.unfused on its first run and restores them on a
# rerun, so a build stage resumed after a failure starts from the same input as the first attempt.
unfused() {
  local d=$1
  if [ -d "$d.unfused" ]; then
    rm -rf "$d.restore"; cp -a "$d.unfused" "$d.restore"; rm -rf "$d"; mv "$d.restore" "$d"
  else
    rm -rf "$d.unfused.tmp"; cp -a "$d" "$d.unfused.tmp"; mv "$d.unfused.tmp" "$d.unfused"
  fi
}
r2_build() {
  unfused experiments/teacher2
  py overlap_fuse.py "$UNL" experiments/teacher2
  py build_pseudo.py --pred experiments/teacher2 --out pseudo_round2 --threshold .45 --min-quality 0 \
    --max-uncertain 4 > experiments/pseudo_round2_summary.json
  py add_ignore_regions.py --pseudo pseudo_round2 --pred experiments/teacher2 --out pseudo_round2_ignore
  py propagate_known.py --pseudo pseudo_round2_ignore --out pseudo_round2_known
}
r3_build() {
  unfused experiments/teacher3
  py build_pseudo.py --pred experiments/teacher3 --out pseudo_round3_soft --soft experiments/teacher3_soft \
    --threshold .3 --min-quality 0 --max-uncertain 5
  py overlap_fuse.py "$UNL" experiments/teacher3
  py build_pseudo.py --pred experiments/teacher3 --out pseudo_round3 --threshold .3 --min-quality 0 --max-uncertain 5
  py add_ignore_regions.py --pseudo pseudo_round3 --pred experiments/teacher3 --out pseudo_round3_ignore
  py propagate_known.py --pseudo pseudo_round3_ignore --out pseudo_round3_known
}
r3_precision_build() {
  py build_pseudo.py --pred experiments/teacher3 --out pseudo_round3_precision_raw --threshold .6 \
    --min-quality 0 --max-uncertain 5
  py add_ignore_regions.py --pseudo pseudo_round3_precision_raw --pred experiments/teacher3 \
    --out pseudo_round3_precision_ignore
  py propagate_known.py --pseudo pseudo_round3_precision_ignore --out pseudo_round3_precision
}
r4_build() {
  unfused experiments/teacher4
  py build_pseudo.py --pred experiments/teacher4 --out pseudo_round4_soft --soft experiments/teacher4_soft \
    --threshold .35 --min-quality 0 --max-uncertain 5
  py overlap_fuse.py "$UNL" experiments/teacher4
  py build_pseudo.py --pred experiments/teacher4 --out pseudo_round4_raw --threshold .5 --min-quality 0 --max-uncertain 5
  py add_ignore_regions.py --pseudo pseudo_round4_raw --pred experiments/teacher4 --out pseudo_round4_ignore
  py propagate_pixels.py --pseudo pseudo_round4_ignore --out pseudo_round4_known
}
r5_build() {
  unfused experiments/teacher5
  py build_pseudo.py --pred experiments/teacher5 --out pseudo_round5_soft --soft experiments/teacher5_soft \
    --threshold .35 --min-quality 0 --max-uncertain 5
  py overlap_fuse.py "$UNL" experiments/teacher5
  py build_pseudo.py --pred experiments/teacher5 --out pseudo_round5_raw --threshold .55 --min-quality 0 --max-uncertain 5
  py add_ignore_regions.py --pseudo pseudo_round5_raw --pred experiments/teacher5 --out pseudo_round5_ignore
  py propagate_pixels.py --pseudo pseudo_round5_ignore --out pseudo_round5_known
}
R5=(--pseudo pseudo_round5_known --labeled-prob .5 --cp .3 --native-prob .65 --balance --pseudo-copy --batch 8
    --size 640 --save-every 3000 --seed 705)

########## group prep: round 0 (annotated images) and the round-1 teacher
if want prep; then
stage seg_r34 train train_seg.py "seg_r34_s4500.pt seg_r34.pt" \
  --iters 4500 --batch 12 --size 512 --save-every 750 --out weights/seg_r34.pt
stage det_r50 train train_det.py "det_r50_s5000.pt det_r50_s6000.pt" \
  --iters 6000 --batch 8 --size 640 --lr .008 --save-every 500 --out weights/det_r50.pt
stage refine train train_refine.py "refine_s2000.pt refine_s4000.pt" \
  --iters 10000 --batch 48 --out weights/refine.pt
stage r1_predict_seg py predict_seg.py --input "$UNL" --output experiments/unlabeled_seg_r34 \
  --weights weights/seg_r34_s4500.pt --tta 4 --save-probs experiments/unlabeled_probs_r34
stage r1_predict_det py predict_det.py --input "$UNL" --output experiments/unlabeled_det5000 \
  --weights weights/det_r50_s5000.pt --size 1000 --batch 8
stage r1_post_refine py post_refine.py --input "$UNL" --pred experiments/unlabeled_det5000 \
  --output experiments/unlabeled_ref2000 --refiner weights/refine_s2000.pt --tta 4 --score .08
stage r1_build_pseudo py build_pseudo.py --pred experiments/unlabeled_ref2000 --seg experiments/unlabeled_seg_r34 \
  --out pseudo_round1 --threshold .65 --min-quality .9
stage r1_build_pseudo_recall py build_pseudo.py --pred experiments/unlabeled_ref2000 --seg experiments/unlabeled_seg_r34 \
  --out pseudo_round1_recall --threshold .25 --min-quality .6 --max-uncertain 5 --agreement .15
stage r1_add_ignore py add_ignore_regions.py --pseudo pseudo_round1_recall --pred experiments/unlabeled_det5000 \
  --out pseudo_round1_recall_ignore
stage trainpred_hybrid_ref2000 py predict_hybrid.py --input $TRAIN_IMG --output experiments/train_hybrid_ref2000 \
  --weights weights/det_r50_s5000.pt --sizes 1000 --tta 1 --refiner weights/refine_s2000.pt --refine-tta 4
stage trainpred_hybrid_ref4000_cfar py predict_hybrid.py --input $TRAIN_IMG --output experiments/train_hybrid_ref4000_cfar \
  --weights weights/det_r50_s6000.pt --sizes 1000 --tta 1 --refiner weights/refine_s4000.pt --refine-tta 4 \
  --cfar .7 --quality-weight .25
stage seg_r34_native train train_seg.py "seg_r34_native.pt" \
  --iters 6000 --batch 12 --size 512 --seed 51 --out weights/seg_r34_native.pt --save-every 1500 \
  --dice image --native-prob .6 --lr .00025 --resume weights/seg_r34.pt
fi

########## group dino1: two-branch detector, round 1
if want dino1; then
need det_r50 r1_add_ignore
stage det_dino det_dino_stage
stage det_dino_pseudo_ft train train_det.py "det_dino_pseudo_ft_s4000.pt det_dino_pseudo_ft_s6000.pt" \
  --arch dino_ft --resume weights/det_dino_s8000.pt --pseudo pseudo_round1_recall_ignore --labeled-prob .5 \
  --balance --cp .3 --native-prob .6 --optimizer adamw --iters 12000 --batch 8 --size 640 --lr .0003 \
  --out weights/det_dino_pseudo_ft.pt --save-every 2000
fi

########## group det1: R50 detector and refiners, round 1
if want det1; then
need det_r50 r1_build_pseudo r1_build_pseudo_recall refine
stage det_pseudo1 train train_det.py "det_pseudo1_s9000.pt det_pseudo1_s12000.pt det_pseudo1_s15000.pt" \
  --resume weights/det_r50_s6000.pt --pseudo pseudo_round1 --labeled-prob .4 --cp .3 --native-prob .5 \
  --iters 18000 --batch 8 --size 640 --lr .003 --out weights/det_pseudo1.pt --save-every 3000
stage refine_pseudo1 train train_refine.py "refine_pseudo1_s6000.pt refine_pseudo1_s8000.pt refine_pseudo1_s10000.pt" \
  --resume weights/refine_s4000.pt --pseudo pseudo_round1 --iters 10000 --batch 48 --lr .00015 \
  --out weights/refine_pseudo1.pt
stage average_r1 average_r1
stage refine_r18_iou train train_refine.py "refine_r18_iou_s4000.pt" \
  --resume weights/refine_pseudo1_avg.pt --pseudo pseudo_round1_recall --iters 6000 --batch 48 --lr .00008 \
  --seed 86 --quality-iou --out weights/refine_r18_iou.pt
fi

########## group seg1: U-Net, centre-point model and ResNet-34 refiner, round 1
if want seg1; then
need r1_add_ignore r1_build_pseudo_recall seg_r34_native
stage seg_pseudo_recall train train_seg.py "seg_pseudo_recall_s12000.pt" \
  --resume weights/seg_r34_native.pt --pseudo pseudo_round1_recall --labeled-prob .4 --cp .3 --native-prob .5 \
  --dice image --balance --iters 12000 --batch 12 --size 512 --lr .00025 --out weights/seg_pseudo_recall.pt \
  --save-every 3000
stage center_pseudo train train_center.py "center_pseudo_s3000.pt center_pseudo_s12000.pt" \
  --pseudo pseudo_round1_recall_ignore --iters 12000 --batch 12 --size 512 --out weights/center_pseudo.pt
stage refine_r34_iou train train_refine.py "refine_r34_iou_s4000.pt refine_r34_iou_s8000.pt refine_r34_iou_s10000.pt" \
  --arch r34 --pseudo pseudo_round1_recall --iters 10000 --batch 48 --lr .0003 --seed 124 --quality-iou \
  --out weights/refine_r34_iou.pt
fi

########## group round2: round-2 teacher, refiners, mask-quality and boundary models
if want round2; then
need center_pseudo det_dino_pseudo_ft det_pseudo1 refine_pseudo1 refine_r18_iou refine_r34_iou \
  trainpred_hybrid_ref2000 trainpred_hybrid_ref4000_cfar
stage teacher2 py predict_hybrid.py --input "$UNL" --output experiments/teacher2 \
  --weights weights/det_pseudo1_s9000.pt weights/det_dino_pseudo_ft_s4000.pt --sizes 1000 --tta 2 --batch-tta \
  --refiner weights/refine_pseudo1_s10000.pt --refine-tta 4 --quality-weight .15
stage r2_build r2_build
stage refine_r34_soft2 train train_refine.py "refine_r34_soft2_s6000.pt" \
  --arch r34 --resume weights/refine_r34_iou_s10000.pt --pseudo pseudo_round2 --iters 6000 --batch 48 \
  --lr .00008 --seed 203 --quality-iou --soft-labels --out weights/refine_r34_soft2.pt
stage refine_dino2 train train_refine.py "refine_dino2_s8000.pt" \
  --arch dino_ft --resume weights/refine_r34_iou_s8000.pt --pseudo pseudo_round2 --quality-iou --soft-labels \
  --iters 8000 --batch 32 --lr .0003 --seed 121 --out weights/refine_dino2.pt
stage refine_dino2natural train train_refine.py "refine_dino2natural_s8000.pt" \
  --arch dino2_ft --resume weights/refine_r34_iou_s8000.pt --pseudo pseudo_round2 --quality-iou --soft-labels \
  --iters 8000 --batch 32 --lr .0003 --seed 143 --out weights/refine_dino2natural.pt
stage trainpred_center3000 py predict_center.py --input $TRAIN_IMG --output experiments/train_center3000 \
  --weights weights/center_pseudo_s3000.pt --refiner weights/refine_pseudo1_s10000.pt --scales 1 1.5 --tta 2 \
  --refine-tta 4
stage trainpred_local_boundary_base py predict_hybrid.py --input $TRAIN_IMG --output experiments/local_boundary_base \
  --weights weights/det_pseudo1_s9000.pt --sizes 1000 --tta 1 --refiner weights/refine_r18_iou_s4000.pt \
  --refiners weights/refine_r34_iou_s8000.pt --refine-tta 4 --quality-weight 1
stage trainpred_local_dino_refiner py predict_hybrid.py --input $TRAIN_IMG --output experiments/local_dino_refiner \
  --weights weights/det_pseudo1_s9000.pt --sizes 1000 --tta 1 --refiner weights/refine_dino2_s8000.pt \
  --refiners weights/refine_r34_soft2_s6000.pt --refine-tta 4 --quality-weight 1
stage quality_native train train_quality.py "quality_native_s8000.pt" \
  --iters 8000 --batch 64 --pseudo pseudo_round2 --out weights/quality_native.pt
stage boundary_r18 train train_boundary.py "boundary_r18_s10000.pt" \
  --arch r18 --pseudo pseudo_round2 --iters 10000 --batch 48 --lr .00015 --out weights/boundary_r18.pt
fi

########## group round3: round-3 teacher (uses round-1 models only) and students
if want round3; then
need average_r1 center_pseudo det_dino_pseudo_ft refine_r34_iou seg_pseudo_recall
stage teacher3 teacher predict_hybrid.py experiments/teacher3 "$RECIPE/configs/teacher3_config.json"
stage r3_build r3_build
stage r3_precision_build r3_precision_build
stage seg_precision3 train train_seg.py "seg_precision3_s8000.pt" \
  --arch r34 --resume weights/seg_pseudo_recall_s12000.pt --iters 8000 --batch 16 --size 512 --lr .00012 \
  --save-every 2000 --labeled-prob .5 --native-prob .65 --pseudo pseudo_round3_precision --cp .3 --balance \
  --pseudo-copy --out weights/seg_precision3.pt
stage det_dino_precision3 train train_det.py "det_dino_precision3_s9000.pt" \
  --iters 9000 --batch 8 --size 640 --save-every 3000 --labeled-prob .5 --native-prob .65 --arch dino_ft \
  --resume weights/det_dino_pseudo_ft_s6000.pt --optimizer adamw --lr .00012 --pseudo pseudo_round3_precision \
  --cp .3 --balance --pseudo-copy --out weights/det_dino_precision3.pt
fi

########## group det2: round-2 detectors
if want det2; then
need average_r1 r2_build
stage det_pseudo2 train train_det.py "det_pseudo2_s12000.pt" \
  --resume weights/det_pseudo1_avg.pt --pseudo pseudo_round2_known --labeled-prob .4 --balance --pseudo-copy \
  --cp .4 --native-prob .6 --iters 12000 --batch 8 --size 640 --lr .002 --out weights/det_pseudo2.pt \
  --save-every 3000
stage det_dino2_pseudo2 train train_det.py "det_dino2_pseudo2_s12000.pt" \
  --arch dino2_ft --resume weights/det_pseudo2_s12000.pt --pseudo pseudo_round2_known --labeled-prob .4 \
  --balance --pseudo-copy --cp .4 --native-prob .5 --optimizer adamw --iters 12000 --batch 8 --size 640 \
  --lr .00025 --out weights/det_dino2_pseudo2.pt --save-every 3000
fi

########## group round4: round-4 teacher and DINOv2 boundary model
if want round4; then
need average_r1 boundary_r18 center_pseudo det_dino_pseudo_ft quality_native refine_dino2 refine_dino2natural \
  refine_r34_soft2 seg_pseudo_recall trainpred_center3000 trainpred_hybrid_ref2000 \
  trainpred_hybrid_ref4000_cfar trainpred_local_boundary_base trainpred_local_dino_refiner
stage teacher4 teacher predict_hybrid.py experiments/teacher4 "$RECIPE/configs/teacher4_config.json"
stage r4_build r4_build
stage boundary_dino2_round4 train train_boundary.py "boundary_dino2_round4_s8000.pt" \
  --arch dino2_ft --pseudo pseudo_round4_known --iters 8000 --batch 32 --lr .0002 \
  --out weights/boundary_dino2_round4.pt
fi

########## group teacher5: round-5 teacher
if want teacher5; then
need average_r1 boundary_dino2_round4 center_pseudo det_dino_precision3 quality_native refine_dino2 \
  refine_dino2natural refine_r34_soft2 seg_precision3
stage teacher5 teacher predict_hybrid.py experiments/teacher5 "$RECIPE/configs/teacher5_config.json"
stage r5_build r5_build
fi

########## group final: round-5 students, DINOv2 mask-quality model, assembly of $OUT/main
if want final; then
need average_r1 det_dino2_pseudo2 det_dino_precision3 r3_precision_build r5_build refine_dino2 refine_dino2natural \
  refine_r34_soft2 seg_precision3 trainpred_center3000 trainpred_hybrid_ref2000 trainpred_hybrid_ref4000_cfar \
  trainpred_local_boundary_base trainpred_local_dino_refiner
stage quality_dino2_3 train train_quality.py "quality_dino2_3_s8000.pt" \
  --arch dino2_ft --pseudo pseudo_round3_precision_raw --iters 8000 --batch 48 --out weights/quality_dino2_3.pt
stage det_round5 train train_det.py "det_round5_s9000.pt" \
  --arch r50 --resume weights/det_pseudo1_avg.pt --iters 9000 --lr .0012 "${R5[@]}" --out weights/det_round5.pt
stage det_dino_round5 train train_det.py "det_dino_round5_s9000.pt" \
  --arch dino_ft --resume weights/det_dino_precision3_s9000.pt --iters 9000 --optimizer adamw --lr .0001 \
  "${R5[@]}" --out weights/det_dino_round5.pt
stage refine_dino2_round5 train train_refine.py "refine_dino2_round5_s6000.pt" \
  --arch dino2_ft --resume weights/refine_dino2natural_s8000.pt --iters 6000 --batch 32 --lr .00006 \
  --pseudo pseudo_round5_known --quality-iou --seed 705 --out weights/refine_dino2_round5.pt
stage refine_r34_round5 train train_refine.py "refine_r34_round5_s4000.pt" \
  --arch r34 --resume weights/refine_r34_soft2_s6000.pt --iters 4000 --batch 48 --lr .00006 \
  --pseudo pseudo_round5_known --quality-iou --seed 705 --out weights/refine_r34_round5.pt
stage refine_dino_round5 train train_refine.py "refine_dino_round5_s6000.pt" \
  --arch dino_ft --resume weights/refine_dino2_s8000.pt --iters 6000 --batch 32 --lr .00006 \
  --pseudo pseudo_round5_known --quality-iou --seed 705 --out weights/refine_dino_round5.pt
stage seg_round5 train train_seg.py "seg_round5_s6000.pt" \
  --arch r34 --resume weights/seg_precision3_s8000.pt --iters 6000 --batch 12 --size 512 --lr .00008 \
  --pseudo pseudo_round5_known --labeled-prob .5 --cp .3 --native-prob .65 --balance --pseudo-copy \
  --dice image --save-every 2000 --seed 705 --out weights/seg_round5.pt
stage boundary_dino_round5 train train_boundary.py "boundary_dino_round5_s8000.pt" \
  --arch dino_ft --pseudo pseudo_round5_known --iters 8000 --batch 32 --lr .0002 \
  --out weights/boundary_dino_round5.pt
fi
########## assemble $OUT/main (group final): inference code, its two option files and the 17 weights
want final || exit 0
need average_r1 boundary_dino2_round4 boundary_dino_round5 boundary_r18 center_pseudo det_dino \
  det_dino2_pseudo2 det_dino_precision3 det_dino_pseudo_ft det_dino_round5 det_pseudo1 det_pseudo2 det_r50 \
  det_round5 quality_dino2_3 quality_native r1_add_ignore r1_build_pseudo r1_build_pseudo_recall \
  r1_post_refine r1_predict_det r1_predict_seg r2_build r3_build r3_precision_build r4_build r5_build refine \
  refine_dino2 refine_dino2_round5 refine_dino2natural refine_dino_round5 refine_pseudo1 refine_r18_iou \
  refine_r34_iou refine_r34_round5 refine_r34_soft2 seg_precision3 seg_pseudo_recall seg_r34 seg_r34_native \
  seg_round5 teacher2 teacher3 teacher4 teacher5 trainpred_center3000 trainpred_hybrid_ref2000 \
  trainpred_hybrid_ref4000_cfar trainpred_local_boundary_base trainpred_local_dino_refiner
FINAL_WEIGHTS="boundary_dino2_round4_s8000.pt boundary_dino_round5_s8000.pt center_pseudo_s12000.pt
  det_dino2_pseudo2_s12000.pt det_dino_round5_s9000.pt det_pseudo1_avg.pt det_round5_s9000.pt
  quality_dino2_3_s8000.pt quality_native_s8000.pt refine_dino2natural_s8000.pt refine_dino2_round5_s6000.pt
  refine_dino2_s8000.pt refine_dino_round5_s6000.pt refine_r34_round5_s4000.pt refine_r34_soft2_s6000.pt
  seg_precision3_s8000.pt seg_round5_s6000.pt"
M="$OUT/main"
rm -rf "$M.tmp"; mkdir -p "$M.tmp/weights" "$M.tmp/profiles"
cp -p "$RECIPE"/infer/* "$M.tmp/"
cp "$RECIPE/configs/config.json" "$M.tmp/config.json"
cp "$RECIPE/configs/validated_final.json" "$M.tmp/profiles/validated_final.json"
for w in $FINAL_WEIGHTS; do cp "weights/$w" "$M.tmp/weights/$w"; done
chmod +x "$M.tmp/run.sh"
rm -rf "$M"; mv "$M.tmp" "$M"
( cd "$M" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS )
log "assembled $M"
