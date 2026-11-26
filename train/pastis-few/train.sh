#!/bin/bash
# Train the pastis-few pipeline on one GPU and write it to $OUT/main.
#   bash train.sh [group]   group: all (default; every stage in one job, then assembly) or one of the
#                           groups in tools/stages.py (GROUPS), each run as its own single-GPU job on a
#                           shared $WORK after the groups it depends on; group "final" also assembles.
#   OUT    output folder (the pipeline goes to $OUT/main)
#   WORK   caches, pseudo-labels, checkpoints and logs; kept across jobs, finished stages are skipped
#   SMOKE_TEST=1    20 training steps per stage and 40 input series (all 20 labelled ones + the first
#                   20 others); same code paths, about 1 GPU-hour or less
#   TRAIN_SEED      random seed for weight initialisation and data sampling (default 20261125)
#   TRAIN_SEEDS_FILE  per-stage seeds (default configs/seeds.json); a listed stage overrides TRAIN_SEED
#   STRICT_DETERMINISTIC    1 (default): deterministic algorithms, same bytes on every run; 0: earlier behaviour
# /app/cache and /app/pseudo are fixed paths in the training code; binds.txt maps them into $WORK.
set -euo pipefail
: "${OUT:?set OUT}" "${WORK:?set WORK}"
RECIPE="${RECIPE:-$(cd "$(dirname "$0")" && pwd)}"
GROUP="${1:-all}"
export RECIPE OUT WORK SMOKE_TEST="${SMOKE_TEST:-0}" TRAIN_SEED="${TRAIN_SEED:-20261125}"
mkdir -p "$WORK"/{weights,logs,done,code} "$OUT" /app/cache /app/pseudo
for d in /app/cache /app/pseudo "$WORK" "$OUT"; do
    touch "$d/.writable" && rm -f "$d/.writable" || { echo "$d is not writable" >&2; exit 1; }
done
python3 - <<'PY'
import torch
print('[train] torch', torch.__version__, 'GPUs visible:', torch.cuda.device_count(), flush=True)
assert torch.cuda.device_count() == 1, 'this recipe expects exactly one visible GPU'
PY

SEL=" $(python3 "$RECIPE/tools/stage.py" --list "$GROUP") " || { echo "unknown group $GROUP" >&2; exit 2; }
want() { [[ "$SEL" == *" $1 "* ]]; }
python3 "$RECIPE/tools/stage.py" --ready "$GROUP"
echo "[train] group $GROUP:$SEL"

if [ "$SMOKE_TEST" = 1 ] && [ ! -s "$WORK/smoke_ids.txt" ]; then
    python3 - <<'PY'
import json, os
from pathlib import Path
work = Path(os.environ['WORK']); src = Path('/app/data/train/inputs')
labelled = sorted(p.stem for p in Path('/app/data/train/labels').glob('*.png'))
others = [p.stem[3:] for p in sorted(src.glob('S2_*.npy')) if p.stem[3:] not in labelled][:20]
ids = labelled + others
(work / 'smoke_ids.txt').write_text('\n'.join(ids) + '\n')
d = work / 'smoke_inputs'; d.mkdir(exist_ok=True)
meta = json.load(open(src / 'metadata.json'))
(d / 'metadata.json').write_text(json.dumps({k: meta[k] for k in ids}))
for k in ids:
    if not (d / f'S2_{k}.npy').exists():
        (d / f'S2_{k}.npy').symlink_to(src / f'S2_{k}.npy')
print('[train] smoke subset:', len(labelled), 'labelled +', len(others), 'other series', flush=True)
PY
fi

stage() { python3 "$RECIPE/tools/stage.py" "$1"; }

# Stages in dependency order (tools/stages.py has the commands and the code step of each).
for name in \
    features seasonal0 seasonal1 utae0 neural1 cache_raw utae_semi0 utae_pretrain neural2 neural2b \
    utae_semi2 pixeltae0 utae_ssl0 graph3 neural3 utae_graph3 utae_ssl_semi3 utae_semi3 pixeltae_semi3 \
    neural4 dino_utae_init utae_ssl4_bal dino_utae4 features2 pixeltae32_init pixeltae32_semi4 \
    utformer96_pretrain pixeltae32_quality_init pixeltae32_mix4 neural5 dino_spectral_init hybrid_init \
    dino_spectral5 hybrid_full5 utae_conf5 utformer96_sup neural6 utformer96_semi6 neural7 \
    utformer_fine_init large6 utformer144_pretrain neural8 utformer_fine8 hybrid_former_init hybrid_former8 \
    fine8 fine192_pretrain fine_embeddings graph9 fine_graph9 calibrated9 utformer144_sup utformer144_semi9 \
    neural11 graph11 fine_graph11 fine192_sup fine192_semi11 neural12 fine144_context_init fine144_context12 \
    neural13 fine_neural13 fine192_neural13 graph11_embeddings graph13 fine144_graph13 neural14 \
    fine192_neural14 fine96_neural14_uniform
do
    if want "$name"; then stage "$name"; fi
done

if [ "$GROUP" = all ] || [ "$GROUP" = final ]; then
    for name in $(python3 "$RECIPE/tools/stage.py" --list all); do
        [ -e "$WORK/done/$name" ] || { echo "stage $name has not finished" >&2; exit 1; }
    done
    python3 "$RECIPE/tools/stage.py" --assemble
    echo "[train] done: $OUT/main"
fi
