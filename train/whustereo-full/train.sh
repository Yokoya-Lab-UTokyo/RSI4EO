#!/bin/bash
# whustereo-full: train the final stereo pipeline from the provided data and base weights, on one GPU.
# usage: bash train.sh            all stages in dependency order on one GPU, then assemble $OUT/main
#        bash train.sh GROUP      only the stages of GROUP (see group() below; or TRAIN_STAGE=GROUP); groups whose prerequisites
#                                 are done can run as separate one-GPU jobs sharing the same $WORK
#        bash train.sh assemble   only assemble $OUT/main (all stages must be done)
# Each stage writes $WORK/done/<stage>.done and is skipped when it exists; a stage refuses to start
# while one of its prerequisites is not done. The working directory is /app/methods/main: code is put
# there per stage (job-local), weights/, logs/ and the two derived json files
# are links into $WORK/main, so jobs running different code versions at the same time do not interfere.
set -euo pipefail
R=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}; W=${WORK:-$PWD/work}; O=${OUT:-$PWD/out}; SMOKE=${SMOKE_TEST:-0}
M=/app/methods/main; S=$R/src
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
log(){ echo "[$(date -u +%F' '%T)] $*"; }

# ---------------------------------------------------------------- per-job setup
G=${1:-${TRAIN_STAGE:-all}}   # group name (one-GPU job of a split run), "all" or "assemble"
mkdir -p "$W/done" "$W/app" "$W/main/weights" "$W/main/logs"
for d in weights logs; do
  if [ -d "$M/$d" ] && [ ! -L "$M/$d" ]; then
    # files the base image ships there are copied once, by the first group (parallel groups write no shared file)
    case $G in all|prep) cp -an "$M/$d/." "$W/main/$d/";; esac
    rm -rf "${M:?}/$d"
  fi
  ln -sfn "$W/main/$d" "$M/$d"
done
for f in local_val.json training_alignment.json; do rm -f "$M/$f"; ln -s "$W/main/$f" "$M/$f"; done
# Paths the training code writes under /app; kept in $WORK so they survive between jobs.
for d in dino_cache dinov2_cache classical_cache calib_base aligned_base refine_teachers teacher_cnn_v2 \
         teacher_aligned_v2 teacher_dino_v2 refine_teachers_v2 teachers_v3_raw refine_teachers_v3 cnn_all_raw \
         refine_teachers_v3_all extra_wide_raw extra_wide_cal extra_wide_cal_all legacy_all_raw teachers_final_raw \
         refine_teachers_final; do
  mkdir -p "$W/app/$d"; rm -rf "/app/$d"; ln -s "$W/app/$d" "/app/$d"
done
for f in calibration_data calibration_aligned calibration_cnn_v2 calibration_aligned_v2 calibration_dino_v2 \
         calibration_v3_cnn calibration_v3_physical calibration_cnn_final calibration_final_physical; do
  rm -f "/app/$f.npz"; ln -s "$W/app/$f.npz" "/app/$f.npz"
done
if [ "$SMOKE" = 1 ]; then
  # Small subset of the provided training pairs (up to 10 per city, plus KM_1 which one stage reads by name).
  python3 - <<'PY'
import json, os
from pathlib import Path
train, full = Path('/app/data/train'), Path('/app/data/train_all')
if not full.exists():
    # /app is this job's own copy of the image: move the provided pairs aside and build a real
    # directory /app/data/train whose files are one-level links to the moved files.
    os.rename(train, full)
    cities = json.load(open(full / 'cities.json')); by = {}
    for i in sorted(cities): by.setdefault(cities[i], []).append(i)
    keep = sorted({i for v in by.values() for i in v[:10]} | ({'KM_1'} & set(cities)))
    for sub in ['inputs/left', 'inputs/right', 'labels']:
        (train / sub).mkdir(parents=True)
        for i in keep: os.symlink(full / sub / f'{i}.tif', train / sub / f'{i}.tif')
    json.dump({i: cities[i] for i in keep}, open(train / 'cities.json', 'w'))
    print('smoke subset', len(keep))
PY
fi
cd "$M"

stage(){ local stage_name_=$1; shift
  if [ -f "$W/done/$stage_name_.done" ]; then log "skip $stage_name_"; return; fi
  # every stage after the prep group also reads the feature caches and alignment by fixed paths
  case " $PREP " in *" $stage_name_ "*) local stage_req_=$(deps "$stage_name_");; *) local stage_req_="$PREP $(deps "$stage_name_")";; esac
  for stage_dep_ in $stage_req_; do
    [ -f "$W/done/$stage_dep_.done" ] || { log "cannot start $stage_name_: prerequisite $stage_dep_ is not done"; exit 3; }
  done
  log "start $stage_name_"; local stage_t0_; stage_t0_=$(date +%s); "$@"; echo "$(( $(date +%s) - stage_t0_ ))" > "$W/done/$stage_name_.done"; log "done $stage_name_ ($(cat "$W/done/$stage_name_.done") s)"; }
at(){ python3 "$S/materialize.py" "$1" "$M" > /dev/null; }          # code version of time $1 (src/versions.tsv)
train(){ python3 "$S/launch.py" "$1"; }                               # 4-GPU data-parallel training run on one GPU
strip(){ python3 "$S/ck.py" strip "$1" "$2"; }                       # checkpoint without EMA state
cfg(){ cp "$S/configs/$1" "$M/$1"; }
calnet(){ python3 train_calibration.py "$@"                           # calibration net (single GPU)
  # smoke only: after a few steps of the stereo nets the hold-out score can stay 0, so no best file is written
  if [ "$SMOKE" = 1 ]; then local o="" p=""; for a in "$@"; do [ "$p" = --out ] && o=$a; p=$a; done
    o=${o:-weights/calibration.pt}; [ -f "$o" ] || cp "${o%.pt}_last.pt" "$o"; fi; }
calsteps(){ if [ "$SMOKE" = 1 ]; then echo 500; else echo "$1"; fi; }
D=2026-11-05T
PREP="init alignment dino_cache dinov2_cache classical_cache"

# ---------------------------------------------------------------- stages
s_init(){ python3 "$S/make_local_val.py"; }
s_stereo_a(){ train stereo_a; }
s_dino_cache(){ at ${D}15:30:18; python3 dino_features.py --gpus 1 > logs/dino_cache.log 2>&1; }
s_stereo_dino(){ train stereo_dino; }
# stereo_dino at step 4500: the initial weights the aligned DINO trainings load
s_dino_late(){ cp weights/stereo_dino.s4500.pt weights/eval_dino_late.pt; }
s_calib_v1(){
  cp weights/stereo_a.s1500.pt weights/active.pt; cfg inference_calib_base.json
  at ${D}15:41:22; python3 infer.py --input /app/data/train/inputs --output /app/calib_base --config inference_calib_base.json > logs/calib_base.log 2>&1
  at ${D}15:44:08; python3 prepare_calibration.py > logs/prepare_calibration.log 2>&1
  at ${D}15:44:56; calnet --steps "$(calsteps 3000)" --out weights/calibration.pt > logs/calibration.log 2>&1; }
s_alignment(){ at ${D}15:49:00; python3 estimate_alignment.py > logs/alignment.log 2>&1; }
s_stereo_aligned(){ train stereo_aligned; }
s_aligned_base(){
  cp weights/stereo_aligned.s1500.pt weights/eval_aligned1500.pt; cfg inference_aligned1500.json; at ${D}16:27:09
  python3 infer.py --input /app/data/train/inputs --output /app/aligned_base --config inference_aligned1500.json > logs/aligned_base.infer.log 2>&1
  python3 prepare_calibration.py --pred /app/aligned_base --out /app/calibration_aligned.npz > logs/prepare_calibration_aligned.log 2>&1
  calnet --data /app/calibration_aligned.npz --out weights/calibration_aligned.pt --steps "$(calsteps 4000)" --seed 88 > logs/calibration_aligned.log 2>&1; }
s_refine_v1(){ at ${D}16:34:35
  python3 apply_calibration_cache.py --data /app/calibration_data.npz --pred /app/calib_base --weights weights/calibration.pt --out /app/refine_teachers/base
  python3 apply_calibration_cache.py --data /app/calibration_aligned.npz --pred /app/aligned_base --weights weights/calibration_aligned.pt --out /app/refine_teachers/aligned; }
s_refinement(){ train refinement; cp weights/refinement.s5000.pt weights/eval_refinement5000.pt; }
s_teachers_v2(){
  cp weights/stereo_a.s12000.pt weights/teacher_cnn_v2.pt; cp weights/stereo_aligned.s4500.pt weights/teacher_aligned_v2.pt
  cfg inference_teacher_cnn_v2.json; cfg inference_teacher_aligned_v2.json; at ${D}17:30:42
  for name in cnn aligned; do
    python3 infer.py --input /app/data/train/inputs --output "/app/teacher_${name}_v2" --config "inference_teacher_${name}_v2.json" > "logs/teacher_${name}_v2.infer.log" 2>&1
    python3 prepare_calibration.py --pred "/app/teacher_${name}_v2" --out "/app/calibration_${name}_v2.npz" > "logs/prepare_${name}_v2.log" 2>&1
    calnet --data "/app/calibration_${name}_v2.npz" --out "weights/calibration_${name}_v2.pt" --steps "$(calsteps 4000)" --seed 981 > "logs/calibration_${name}_v2.log" 2>&1
    python3 apply_calibration_cache.py --data "/app/calibration_${name}_v2.npz" --pred "/app/teacher_${name}_v2" --weights "weights/calibration_${name}_v2.pt" --out "/app/refine_teachers_v2/$name"
  done; }
s_refinement_v2(){ train refinement_v2; }
s_teacher_dino_v2(){
  cp weights/stereo_dino.s10500.pt weights/teacher_dino_v2.pt; cfg inference_teacher_dino_v2.json; at ${D}17:50:29
  python3 infer.py --input /app/data/train/inputs --output /app/teacher_dino_v2 --config inference_teacher_dino_v2.json > logs/teacher_dino_v2.infer.log 2>&1
  python3 prepare_calibration.py --pred /app/teacher_dino_v2 --out /app/calibration_dino_v2.npz > logs/prepare_dino_v2.log 2>&1
  calnet --data /app/calibration_dino_v2.npz --out weights/calibration_dino_v2.pt --steps "$(calsteps 4000)" --seed 983 > logs/calibration_dino_v2.log 2>&1
  python3 apply_calibration_cache.py --data /app/calibration_dino_v2.npz --pred /app/teacher_dino_v2 --weights weights/calibration_dino_v2.pt --out /app/refine_teachers_v2/dino; }
s_dino_relative(){ at ${D}18:11:11
  python3 align_teacher.py --reference /app/refine_teachers_v2/aligned --source /app/refine_teachers_v2/dino --out /app/refine_teachers_v2/dino_relative; }
s_distribution(){ cp weights/refinement_v2.s7000.pt weights/refinement_v2_best.pt; train distribution; }
s_distribution_three(){ cp weights/distribution.s4000.pt weights/distribution_best.pt; train distribution_three; }
s_dinov2_cache(){ at ${D}19:09:06; python3 cache_dinov2.py --gpus 1 > logs/dinov2_cache.log 2>&1; }
s_stereo_aligned_dinov2(){ cp weights/stereo_aligned.s7500.pt weights/dinov2_init.pt; train stereo_aligned_dinov2; }
s_stereo_aligned_dino(){ cp weights/stereo_aligned.s7500.pt weights/aligned_dino_init.pt; train stereo_aligned_dino; }
s_stereo_full(){ cp weights/stereo_aligned.s9000.pt weights/full_init.pt; train stereo_full; }
s_distribution_full(){ cp weights/distribution_three.s4500.pt weights/distribution_three_best.pt; train distribution_full; }
s_stereo_cnn_all(){ strip weights/stereo_a.pt weights/cnn_final.pt; train stereo_cnn_all; }
s_distribution_capacity(){
  cp weights/distribution_full.s3000.pt weights/full_distribution_init.pt; at ${D}20:39:09
  python3 expand_refiner.py --source weights/full_distribution_init.pt --out weights/distribution_capacity_init.pt > logs/expand_refiner.log 2>&1
  train distribution_capacity; }
s_stereo_dino3_fine(){ cp weights/stereo_aligned_dino.s2000.pt weights/dino3_fine_init.pt; train stereo_dino3_fine; }
s_stereo_dino2_fine(){ cp weights/stereo_aligned_dinov2.s1000.pt weights/dino2_fine_init.pt; train stereo_dino2_fine; }
s_teachers_v3(){
  strip weights/stereo_a.pt weights/v3_cnn.pt; strip weights/stereo_dino3_fine.s750.pt weights/v3_physical.pt
  strip weights/stereo_full.s750.pt weights/v3_full.pt
  strip weights/stereo_dino2_fine.s750.pt weights/v3_dino2.pt; cfg training_teachers_v3.json; at ${D}21:08:50
  python3 predict_training_cache.py --config training_teachers_v3.json --output /app/teachers_v3_raw > logs/teachers_v3_raw.log 2>&1
  for name in cnn physical; do
    python3 prepare_calibration.py --pred "/app/teachers_v3_raw/$name" --out "/app/calibration_v3_$name.npz" > "logs/prepare_calibration_v3_$name.log" 2>&1
    calnet --data "/app/calibration_v3_$name.npz" --out "weights/calibration_v3_$name.pt" --steps "$(calsteps 4000)" --seed 981 > "logs/calibration_v3_$name.log" 2>&1
    python3 apply_calibration_cache.py --data "/app/calibration_v3_$name.npz" --pred "/app/teachers_v3_raw/$name" --weights "weights/calibration_v3_$name.pt" --out "/app/refine_teachers_v3/$name" > "logs/apply_calibration_v3_$name.log" 2>&1
  done
  for name in legacy full dino2; do
    python3 align_teacher.py --reference /app/refine_teachers_v3/physical --source "/app/teachers_v3_raw/$name" --out "/app/refine_teachers_v3/$name" > "logs/align_v3_$name.log" 2>&1
  done; }
s_distribution_v3_matching(){ cp weights/distribution_capacity.s2500.pt weights/capacity_init.pt; train distribution_v3_matching; }
s_stereo_legacy_all(){ strip weights/stereo_dino.pt weights/v3_legacy.pt; train stereo_legacy_all; }
s_stereo_wide(){
  cp weights/stereo_dino3_fine.s1500.pt weights/champion_dino3_fine.pt; at ${D}21:42:47
  python3 expand_stereo.py > logs/expand_stereo.log 2>&1
  train stereo_wide; }
s_cnn_all_cache(){
  strip weights/stereo_cnn_all.pt weights/eval_cnn_all.pt; cfg training_cnn_all.json; at ${D}21:38:23
  python3 predict_training_cache.py --config training_cnn_all.json --output /app/cnn_all_raw > logs/cnn_all_raw.log 2>&1
  python3 prepare_calibration.py --pred /app/cnn_all_raw/cnn --out /app/calibration_cnn_final.npz > logs/prepare_calibration_cnn_final.log 2>&1
  calnet --data /app/calibration_cnn_final.npz --out weights/calibration_cnn_final.pt --all-data --steps "$(calsteps 4000)" --seed 1812 > logs/calibration_cnn_final.log 2>&1
  cp weights/calibration_cnn_final_last.pt weights/eval_calibration_cnn_final.pt; }
s_v3_all(){ at ${D}21:47:56
  calnet --data /app/calibration_v3_physical.npz --out weights/calibration_v3_physical_all.pt --all-data --steps "$(calsteps 4000)" --seed 1812 > logs/calibration_v3_physical_all.log 2>&1
  cp weights/calibration_v3_physical_all_last.pt weights/eval_calibration_v3_physical_all.pt
  python3 apply_calibration_cache.py --data /app/calibration_v3_physical.npz --pred /app/teachers_v3_raw/physical --weights weights/eval_calibration_v3_physical_all.pt --out /app/refine_teachers_v3_all/physical > logs/apply_v3_all_physical.log 2>&1
  python3 apply_calibration_cache.py --data /app/calibration_cnn_final.npz --pred /app/cnn_all_raw/cnn --weights weights/eval_calibration_cnn_final.pt --out /app/refine_teachers_v3_all/cnn > logs/apply_v3_all_cnn.log 2>&1
  for name in legacy full dino2; do
    python3 align_teacher.py --reference /app/refine_teachers_v3_all/physical --source "/app/teachers_v3_raw/$name" --out "/app/refine_teachers_v3_all/$name" > "logs/align_v3_all_$name.log" 2>&1
  done; }
s_classical_cache(){ at ${D}22:13:03; python3 cache_classical_evidence.py > logs/cache_classical_evidence.log 2>&1; }
s_distribution_v3_sgm(){
  cp weights/distribution_v3_matching.s2500.pt weights/sgm_head_init.pt; train distribution_v3_sgm
  cp weights/distribution_v3_sgm.s1500.pt weights/eval_v3_sgm_fixed.pt; }
s_stereo_final_dino3(){ strip weights/stereo_dino3_fine.pt weights/final_init_dino3.pt; train stereo_final_dino3; }
s_stereo_final_dino2(){ strip weights/stereo_dino2_fine.s3000.pt weights/final_init_dino2.pt; train stereo_final_dino2; }
s_stereo_final_full(){ strip weights/stereo_full.pt weights/final_init_full.pt; train stereo_final_full; }
s_extra_wide(){
  strip weights/stereo_wide.s2500.pt weights/eval_extra_wide.pt; cfg training_extra_wide.json; at ${D}23:08:56
  python3 predict_training_cache.py --config training_extra_wide.json --output /app/extra_wide_raw > logs/extra_wide_raw.log 2>&1
  python3 align_teacher.py --reference /app/refine_teachers_v3/physical --source /app/extra_wide_raw/wide --out /app/extra_wide_cal > logs/extra_wide_align.log 2>&1
  train distribution_extra_wide
  cp weights/distribution_extra_wide.s1000.pt weights/eval_distribution_extra_wide.pt; }
s_stereo_final_wide(){ strip weights/stereo_wide.pt weights/wide_all_init.pt; train stereo_final_wide; }
s_extra_wide_all(){
  cp weights/eval_distribution_extra_wide.pt weights/extra_wide_all_init.pt; at ${D}23:27:37
  python3 align_teacher.py --reference /app/refine_teachers_v3_all/physical --source /app/extra_wide_raw/wide --out /app/extra_wide_cal_all > logs/extra_wide_all_align.log 2>&1
  train distribution_extra_wide_all
  cp weights/distribution_extra_wide_all.pt weights/eval_distribution_extra_wide_all.pt; }
s_legacy_all_cache(){
  strip weights/stereo_legacy_all.pt weights/eval_legacy_all_cache.pt; cfg training_legacy_all_cache.json; at ${D}23:51:07
  python3 predict_training_cache.py --config training_legacy_all_cache.json --output /app/legacy_all_raw > logs/legacy_all_cache.log 2>&1; }
s_final_teachers(){
  strip weights/eval_cnn_all.pt weights/final_teacher_cnn.pt; strip weights/stereo_final_dino3.pt weights/final_teacher_physical.pt
  strip weights/stereo_legacy_all.pt weights/final_teacher_legacy.pt; strip weights/stereo_final_full.pt weights/final_teacher_full.pt
  strip weights/stereo_final_dino2.pt weights/final_teacher_dino2.pt; strip weights/stereo_final_wide.pt weights/final_teacher_wide.pt
  cfg training_teachers_final_refresh.json; at ${D}23:51:21
  for d in cnn cnn_std; do python3 "$S/ck.py" reuse "/app/cnn_all_raw/$d" "/app/teachers_final_raw/$d"; done
  for d in legacy legacy_std; do python3 "$S/ck.py" reuse "/app/legacy_all_raw/$d" "/app/teachers_final_raw/$d"; done
  python3 predict_training_cache.py --config training_teachers_final_refresh.json --output /app/teachers_final_raw > logs/teachers_final_raw.log 2>&1
  python3 prepare_calibration.py --pred /app/teachers_final_raw/physical --out /app/calibration_final_physical.npz > logs/prepare_calibration_final_physical.log 2>&1
  calnet --data /app/calibration_final_physical.npz --out weights/calibration_final_physical.pt --all-data --steps "$(calsteps 4000)" --seed 1812 > logs/calibration_final_physical.log 2>&1
  cp weights/calibration_final_physical_last.pt weights/eval_calibration_final_physical.pt
  python3 "$S/ck.py" reuse /app/refine_teachers_v3_all/cnn /app/refine_teachers_final/cnn
  python3 apply_calibration_cache.py --data /app/calibration_final_physical.npz --pred /app/teachers_final_raw/physical --weights weights/eval_calibration_final_physical.pt --out /app/refine_teachers_final/physical > logs/apply_final_physical.log 2>&1
  for name in legacy full dino2 wide; do
    python3 align_teacher.py --reference /app/refine_teachers_final/physical --source "/app/teachers_final_raw/$name" --out "/app/refine_teachers_final/$name" > "logs/align_final_$name.log" 2>&1
  done; }
s_final_head(){
  cp weights/eval_distribution_extra_wide_all.pt weights/final_head_init_0.pt; train distribution_final_0
  cp weights/distribution_final_0.pt weights/eval_final_head_0.pt; }
s_assemble(){
  rm -rf "$O/main"; mkdir -p "$O/main/weights"; cp "$R"/infer/* "$O/main/"; chmod +x "$O/main/run.sh"
  for f in final_teacher_cnn final_teacher_physical final_teacher_legacy final_teacher_full final_teacher_dino2 \
           final_teacher_wide eval_calibration_cnn_final eval_calibration_final_physical eval_final_head_0; do
    cp "weights/$f.pt" "$O/main/weights/$f.pt"
  done
  ( cd "$O/main" && sha256sum run.sh inference.json weights/*.pt ); }

deps(){ case $1 in
  init) echo "";;
  alignment) echo "";;
  dino_cache) echo "";;
  dinov2_cache) echo "";;
  classical_cache) echo "";;
  stereo_a) echo "init";;
  stereo_dino) echo "init dino_cache";;
  stereo_aligned) echo "init alignment";;
  calib_v1) echo "stereo_a";;
  dino_late) echo "stereo_dino";;
  aligned_base) echo "stereo_aligned";;
  refine_v1) echo "calib_v1 aligned_base";;
  refinement) echo "refine_v1";;
  teachers_v2) echo "stereo_a stereo_aligned";;
  refinement_v2) echo "refinement teachers_v2";;
  teacher_dino_v2) echo "stereo_dino";;
  dino_relative) echo "teachers_v2 teacher_dino_v2";;
  distribution) echo "refinement_v2";;
  distribution_three) echo "distribution dino_relative";;
  stereo_aligned_dinov2) echo "stereo_aligned dinov2_cache dino_late";;
  stereo_aligned_dino) echo "stereo_aligned dino_cache dino_late";;
  stereo_full) echo "stereo_aligned";;
  distribution_full) echo "distribution_three";;
  stereo_cnn_all) echo "stereo_a";;
  distribution_capacity) echo "distribution_full";;
  stereo_dino3_fine) echo "stereo_aligned_dino";;
  stereo_dino2_fine) echo "stereo_aligned_dinov2";;
  teachers_v3) echo "stereo_a stereo_dino3_fine stereo_legacy_all stereo_full stereo_dino2_fine";;
  distribution_v3_matching) echo "distribution_capacity teachers_v3";;
  stereo_legacy_all) echo "stereo_dino";;
  stereo_wide) echo "stereo_dino3_fine";;
  cnn_all_cache) echo "stereo_cnn_all";;
  v3_all) echo "teachers_v3 cnn_all_cache";;
  distribution_v3_sgm) echo "distribution_v3_matching classical_cache";;
  stereo_final_dino3) echo "stereo_dino3_fine";;
  stereo_final_dino2) echo "stereo_dino2_fine";;
  stereo_final_full) echo "stereo_full";;
  extra_wide) echo "stereo_wide teachers_v3 distribution_v3_sgm";;
  stereo_final_wide) echo "stereo_wide";;
  extra_wide_all) echo "extra_wide v3_all";;
  legacy_all_cache) echo "stereo_legacy_all";;
  final_teachers) echo "cnn_all_cache stereo_final_dino3 stereo_legacy_all stereo_final_full stereo_final_dino2 stereo_final_wide legacy_all_cache v3_all";;
  final_head) echo "final_teachers extra_wide_all";;
  *) echo "";; esac; }
group(){ case $1 in   # one-GPU jobs; a group starts when the groups after "after:" are done
  prep) echo "init alignment dino_cache dinov2_cache classical_cache";;   # after: -
  cnn) echo "stereo_a calib_v1";;   # after: prep
  cnnall) echo "stereo_cnn_all cnn_all_cache";;   # after: cnn
  dino) echo "stereo_dino dino_late";;   # after: prep
  legacy) echo "teacher_dino_v2 stereo_legacy_all legacy_all_cache";;   # after: dino
  aligned) echo "stereo_aligned";;   # after: prep
  adino) echo "stereo_aligned_dino stereo_dino3_fine";;   # after: aligned dino
  adinov2) echo "stereo_aligned_dinov2 stereo_dino2_fine";;   # after: aligned dino
  full) echo "stereo_full";;   # after: aligned
  wide) echo "stereo_wide";;   # after: adino
  finwide) echo "stereo_final_wide";;   # after: wide
  findino3) echo "stereo_final_dino3";;   # after: adino
  findino2) echo "stereo_final_dino2";;   # after: adinov2
  finfull) echo "stereo_final_full";;   # after: full
  heads) echo "aligned_base refine_v1 refinement teachers_v2 refinement_v2 dino_relative distribution distribution_three distribution_full distribution_capacity";;   # after: cnn legacy aligned
  v3a) echo "teachers_v3";;   # after: cnn legacy adino adinov2 full
  v3b) echo "distribution_v3_matching v3_all distribution_v3_sgm extra_wide extra_wide_all";;   # after: v3a heads cnnall wide
  final) echo "final_teachers final_head";;   # after: v3b legacy finwide findino3 findino2 finfull
  *) echo "unknown group $1" >&2; exit 2;; esac; }
ALL="init alignment dino_cache dinov2_cache classical_cache stereo_a stereo_dino dino_late stereo_aligned calib_v1 aligned_base   refine_v1 refinement teachers_v2 refinement_v2 teacher_dino_v2 dino_relative distribution distribution_three   stereo_aligned_dinov2 stereo_aligned_dino stereo_full distribution_full stereo_cnn_all distribution_capacity   stereo_dino3_fine stereo_dino2_fine stereo_legacy_all teachers_v3 distribution_v3_matching stereo_wide cnn_all_cache   v3_all distribution_v3_sgm stereo_final_dino3 stereo_final_dino2 stereo_final_full extra_wide stereo_final_wide   extra_wide_all legacy_all_cache final_teachers final_head"
case $G in
  all) for s in $ALL; do stage "$s" "s_$s"; done; s_assemble ;;
  assemble) for s in $ALL; do [ -f "$W/done/$s.done" ] || { log "stage $s is not done"; exit 3; }; done; s_assemble ;;
  *) for s in $(group "$G"); do stage "$s" "s_$s"; done ;;
esac
log "group $G finished"
