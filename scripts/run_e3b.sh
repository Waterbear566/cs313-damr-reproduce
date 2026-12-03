#!/usr/bin/env bash
# E3b: 4 baseline (AnomalyTransformer, DCdetector, TFMAE, MtsCID) x PSM/MSL/SMD x seed 16/17/18 = 36 lượt.
# Chạy từ gốc repo:  bash scripts/run_e3b.sh [dataset ...]        (mặc định: PSM MSL SMD)
# Chọn model/seed:   MODELS="TFMAE DCdetector" SEEDS="16" bash scripts/run_e3b.sh PSM
# Epoch, batch size và các siêu tham số khác lấy theo preset từng dataset trong run.py (theo repo gốc).
# Lượt đã có trong CSV thì runner báo trùng và dừng lượt đó; script ghi lại rồi chạy tiếp,
# cuối cùng in danh sách lượt lỗi/bỏ qua (xem log tương ứng trong logs/).
set -uo pipefail
export PYTHONWARNINGS="ignore::UserWarning"
DATASETS=(${@:-PSM MSL SMD})
MODELS=(${MODELS:-AnomalyTransformer DCdetector TFMAE MtsCID})
SEEDS=(${SEEDS:-16 17 18})
EXP=${EXP:-E3}
mkdir -p logs
failed=()
for ds in "${DATASETS[@]}"; do
  dpath="DAMR/data/${ds,,}"
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      echo "=== ${model} | ${ds} | seed ${seed} ==="
      if ! python "baselines/${model}/run.py" --dataset "$ds" --data_path "$dpath" --seed "$seed" --exp "$EXP" 2>&1 \
          | tee -a "logs/${EXP}_${model}_${ds}_seed${seed}.log"; then
        failed+=("${model}/${ds}/seed${seed}")
      fi
    done
  done
done
if ((${#failed[@]})); then
  echo "[LỖI/BỎ QUA] ${failed[*]}"
  exit 1
fi
echo "[XONG] Tất cả lượt chạy thành công."
