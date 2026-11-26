#!/bin/bash
# CityNav language-goal aerial navigation: train every component of the final policy from the
# pretrained backbones and the training data, on one GPU, then assemble the inference package.
#
# Environment:
#   RECIPE  this directory (read-only is fine)
#   WORK    scratch directory for checkpoints and logs of the intermediate stages
#   OUT     the inference package is written to $OUT/main/
#   TRAIN_SEED   global seed (default 20261124); scripts that set their own seeds keep them
#   SMOKE_TEST  1 = run every stage on a few items / steps to check the chain end to end
# Expects the training data in /app/data/train, the backbones in /opt/checkpoints/hf,
# the simulator package in /opt/citynav, and a writable /app/cache.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
WORK=${WORK:?set WORK}
OUT=${OUT:?set OUT}
SMOKE=${SMOKE_TEST:-0}
export TRAIN_SEED=${TRAIN_SEED:-20261124}
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

RUN=$WORK/run
mkdir -p "$RUN/artifacts" "$RUN/logs" /app/cache "$OUT"
cd "$RUN"
S=$RECIPE/stages

# GPU memory trace of this job's GPU, for the README numbers.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" -l 30 > "$OUT/gpu_memory.csv" 2>/dev/null &
    TRACE=$!
    trap 'kill $TRACE 2>/dev/null || true' EXIT
fi

stage() {  # stage <log name> <stage dir> <script> [args...]
    local name=$1; shift
    local t0=$(date +%s)
    echo "=== $(date -u +%FT%TZ) start $name"
    python "$RECIPE/tools/seeded_run.py" "$@" > "logs/$name.log" 2>&1 || { echo "stage $name failed"; tail -n 40 "logs/$name.log"; exit 1; }
    echo "=== $(date -u +%FT%TZ) done  $name ($(( $(date +%s) - t0 )) s)"
    tail -n 3 "logs/$name.log"
}
pick() { if [ "$SMOKE" = 1 ]; then echo "$2"; else echo "$1"; fi; }  # pick <full> <smoke>

# 1. Geometry, landmark and detection maps, and frozen Qwen3-VL-2B language features.
stage prepare        $S/01_features prepare.py
for k in 0 1 2; do
    stage text$k     $S/01_features encode_text.py --shard $k --shards 3
done

# 2. Language/landmark spatial prior: a scene-disjoint copy (used to centre training views)
#    and the deployed copy trained on all 24 scenes.
stage prior_disjoint      $S/02_prior train_prior.py --epochs $(pick 30 1)
cp artifacts/prior.pt artifacts/prior_disjoint.pt
stage prior_all      $S/02_prior train_prior.py --epochs $(pick 25 1) --all --name prior_all
stage cache_prior    $S/03_prior_cache cache_prior.py

# 3. DINOv3 satellite features and the visual refiner.
stage vision         $S/04_vision_features encode_vision.py
stage visual_masked_all $S/05_visual_refiner train_visual.py --epochs $(pick 16 1) --all --name visual_masked_all

# 4. Vehicle density model: Qwen3-VL-4B LoRA on scene-disjoint scenes, a mixture-density head,
#    full-data continuation with the extra object descriptions, a 1280-pixel head, and a short
#    1280-pixel fine-tune. Effective batch 16 = 8 x 2 accumulation steps.
stage vlm4_disjoint        $S/06_vlm4 train_vlm.py --epochs $(pick 3 2) --batch 8 --accum 2 --name vlm4_disjoint
if [ "$SMOKE" = 1 ]; then
    stage mdn4_disjoint    $S/07_density_scene_disjoint train_mdn.py --epochs 1 --batch 10 --all
    stage extra      $S/08_extra_descriptions prepare_extra.py --metadata-only
    cp /app/cache/extra_raw.json /app/cache/extra_episodes.json
else
    stage mdn4_disjoint    $S/07_density_scene_disjoint train_mdn.py --epochs 3 --batch 10
    stage extra      $S/08_extra_descriptions prepare_extra.py
fi
stage mdn_all        $S/09_density_all train_mdn.py --epochs 2 --batch 12 --resume artifacts/mdn4_disjoint --all --name mdn_all --head-lr 0.0002 --encoder-lr 0.000006 --extra /app/cache/extra_episodes.json --epoch-offset 3
stage mdn_all1_head1280_nll $S/10_density_head1280 tune_mdn_head.py --adapter artifacts/mdn_all_epoch1 --cache "$RUN/mdn_all1_features1280.pt" --all --extract --views 1 --batch 12 --epochs $(pick 35 3) --image-size 1280 --name mdn_all1_head1280_nll
stage mdn_highres_all500 $S/11_density_highres train_mdn.py --epochs 1 --steps $(pick 500 3) --batch 8 --resume artifacts/mdn_all1_head1280_nll --all --name mdn_highres_all500 --head-lr .00005 --encoder-lr .000002 --image-size 1280 --epoch-offset 10

# 5. Coordinate model: Qwen3-VL-8B LoRA from the pretrained base on all scenes, three epochs.
stage vlm8_clean_all $S/12_vlm8 train_vlm.py --model /opt/checkpoints/hf/Qwen3-VL-8B-Instruct --epochs 3 --batch 8 --accum 2 --all --name vlm8_clean_all --lr .0001 --image-size 640 --global-prob .15

# 6. Inference package.
rm -rf "$OUT/main"
mkdir -p "$OUT/main/artifacts"
cp -r "$RECIPE/infer/." "$OUT/main/"
cp artifacts/prior_all.pt "$OUT/main/artifacts/prior.pt"
cp artifacts/visual_masked_all.pt "$OUT/main/artifacts/visual_masked_all.pt"
cp -r artifacts/vlm8_clean_all_epoch2 "$OUT/main/artifacts/vlm8_clean_all_epoch2"
cp -r artifacts/mdn_highres_all500 "$OUT/main/artifacts/mdn_highres_all500"
chmod -R a+rX "$OUT/main"
mkdir -p "$OUT/stage_logs" && cp logs/*.log "$OUT/stage_logs/" 2>/dev/null || true
echo "=== $(date -u +%FT%TZ) package ready: $OUT/main"
ls -la "$OUT/main/artifacts"
