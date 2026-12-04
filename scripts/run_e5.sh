#!/bin/bash
# E5 đầy đủ (Hình 5 bài báo): DAMR full / single-scale / w/o MSASB + MtsCID, MTGFlow, Anomaly Transformer
# dưới nhiễu Gaussian sigma ∈ {0, 0.5, 1, 1.5, 2}, seed 16–18, cùng một mảng nhiễu (noise_seed 0).
#
# Cách dùng (từ gốc repo):  bash scripts/run_e5.sh [DATASET=PSM] [GPU_ID=0]
#   SKIP_TRAIN=1  bỏ bước train DAMR single-scale (đã có checkpoints/E4/<DS>_single_scale_seed_*)
#   CKPT=best     chỉ chấm DAMR ở epoch code gốc chọn -> E5_noise_best.csv, E5_summary_best.csv
#                 (mặc định last = epoch cuối, chấm DAMR + baseline -> E5_noise.csv, E5_summary.csv)
#
# CSV kết quả chỉ ghi nối, nên trước mỗi bước script bỏ dòng cũ của DATASET (bản cũ giữ ở <file>.bak).
#
# Checkpoint cần giải nén sẵn vào gốc repo (Drive chung):
#   checkpoints/E2/<DS>_seed_{16,17,18}             e2_outputs_seeds16-25.zip
#   checkpoints/E4/<DS>_wo_MSASB_seed_{16,17,18}    e4_outputs.zip
#   checkpoints/E3/{AnomalyTransformer,MtsCID}/...  E3b_checkpoints_36_runs.zip
#   checkpoints/E3/MTGFlow/MTGFlow_<DS>_seed*_*/    E3a_checkpoints_45_runs.zip
set -euo pipefail
DATASET=${1:-PSM}
GPU=${2:-0}
CKPT=${CKPT:-last}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEVICE=cuda:$GPU
python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || DEVICE=cpu
cd "$ROOT"
mkdir -p logs

# 1. DAMR single-scale (MSASB 1 scale phổ): biến thể mới, cần train 3 lượt như E4.
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  [ "$DEVICE" = cpu ] && echo "CẢNH BÁO: không có GPU, train single-scale trên CPU sẽ rất lâu (dùng SKIP_TRAIN=1 nếu đã có checkpoint)"
  python3 scripts/clear_results.py results/E4/E4_DAMR_ablation.csv --where variant=single_scale "dataset=$DATASET"
  VARIANTS="single_scale" E4_DEVICE="$DEVICE" bash scripts/run_e4.sh "$DATASET" "$GPU"
fi
DAMR_CSV=results/E5/E5_noise.csv; [ "$CKPT" = best ] && DAMR_CSV=results/E5/E5_noise_best.csv
python3 scripts/clear_results.py "$DAMR_CSV" "--where" "dataset=$DATASET"

# 2. DAMR: chấm 3 biến thể.
RUNS=()
for V in "" "_single_scale"; do
  for S in 16 17 18; do
    D=checkpoints/E2; [ -n "$V" ] && D=checkpoints/E4
    RUNS+=("$D/${DATASET}${V}_seed_$S")
  done
done
for S in 16 17 18; do RUNS+=("checkpoints/E4/${DATASET}_wo_MSASB_seed_$S"); done
python3 scripts/run_e5.py --runs "${RUNS[@]}" --ckpt "$CKPT" --device "$DEVICE" \
  2>&1 | tee "logs/E5_${DATASET}_DAMR_${CKPT}.log"

# Với CKPT=best chỉ có bảng phụ DAMR: baseline luôn dùng epoch cuối, đã nằm trong E5_noise.csv.
if [ "$CKPT" = best ]; then
  python3 scripts/summarize_e5.py results/E5/E5_noise_best.csv --out results/E5/E5_summary_best.csv
  exit 0
fi

# 3. Baseline: chấm checkpoint epoch cuối của E3 (ghi vào results/E5/E5_noise.csv, đã bỏ dòng cũ ở trên).
python3 scripts/run_e5_baselines.py --dataset "$DATASET" --device "$DEVICE" \
  --models AnomalyTransformer MtsCID MTGFlow \
  2>&1 | tee "logs/E5_${DATASET}_baselines.log"

# 4. Bảng mean ± std theo mức nhiễu.
python3 scripts/summarize_e5.py results/E5/E5_noise.csv --out results/E5/E5_summary.csv
