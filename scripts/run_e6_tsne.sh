#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
python scripts/e6_tsne_msl.py \
  --data-path "${MSL_DATA_PATH:-DAMR/data/msl}" \
  --e2-root "${E2_ROOT:-checkpoints/E2}" \
  --e4-root "${E4_ROOT:-checkpoints/E4}" \
  --seeds ${TSNE_SEEDS:-16 17 18} \
  --checkpoint-file "${CHECKPOINT_FILE:-model_last.pt}" \
  --batch-size "${BATCH_SIZE:-512}" \
  --max-points "${MAX_TSNE_POINTS:-3000}" \
  --sample-seed "${SAMPLE_SEED:-42}" \
  --device "${DEVICE:-cuda:0}" \
  --output-dir "${OUTPUT_DIR:-results/E6}" \
  "$@"
