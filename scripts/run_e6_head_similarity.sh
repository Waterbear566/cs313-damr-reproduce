#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
python scripts/e6_head_similarity_psm.py \
  --data-path "${PSM_DATA_PATH:-DAMR/data/psm}" \
  --checkpoint-root "${E2_ROOT:-checkpoints/E2}" \
  --seeds ${HEAD_SEEDS:-16 17 18 19 20 21 22 23 24 25} \
  --checkpoint-file "${CHECKPOINT_FILE:-model_last.pt}" \
  --batch-size "${BATCH_SIZE:-512}" \
  --device "${DEVICE:-cuda:0}" \
  --output-dir "${OUTPUT_DIR:-results/E6}" \
  "$@"
