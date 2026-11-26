#!/bin/bash
# Train the SEVIR nowcasting ensemble from scratch on one GPU and assemble $OUT/main.
#   OUT   output directory (the pipeline goes to $OUT/main)
#   WORK  directory for checkpoints and intermediate weights (can be removed afterwards)
#   SMOKE_TEST=1         run every stage for only a few steps to check the whole chain
#   TRAIN_STAGE=<part>    run one group of stages from configs/parts.json (separate jobs share WORK);
#                         TRAIN_STAGE=assemble only builds $OUT/main from finished stages
#   TRAIN_STAGES=a,b,...  run only these stages
#   TRAIN_ASSEMBLE=0      do not build $OUT/main
# Starting it again skips finished stages and continues an interrupted one.
set -euo pipefail
RECIPE=${RECIPE:-$(cd "$(dirname "$0")" && pwd)}
OUT=${OUT:?set OUT}
WORK=${WORK:?set WORK}
extra=()
[ "${SMOKE_TEST:-0}" = 1 ] && extra+=(--smoke)
[ -n "${TRAIN_STAGE:-}" ] && extra+=(--part "$TRAIN_STAGE")
[ -n "${TRAIN_STAGES:-}" ] && extra+=(--stages "$TRAIN_STAGES")
[ "${TRAIN_ASSEMBLE:-1}" = 0 ] && extra+=(--no-assemble)
python3 -u "$RECIPE/src/pipeline.py" --recipe "$RECIPE" --work "$WORK" --out "$OUT" "${extra[@]}"
