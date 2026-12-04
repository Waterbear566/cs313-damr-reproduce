# TFMAE – E3b

Bài báo: *Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection* (ICDE 2024). Code gốc: https://github.com/LMissher/TFMAE @ commit `b1e794c6ec27c2b0639c182bc4b6fa0f5f0ba563`

## Nguồn
- `_original_source/` là code gốc của tác giả. `run.py` import `MTFA` từ đây, nên `variant=official_source_adapted`.
- Bản gốc dùng biến `device` toàn cục trong `TemEnc.forward`; runner truyền device qua tham số `dev`.

## Khác bản gốc (theo protocol chung của nhóm)
- Dữ liệu: `common.data.load_split`, window 60, step 10, validation 20% train theo seed.
- Loss giống solver gốc: `con - adv` (KL đối xứng giữa attention miền thời gian và miền tần số).
- Điểm bất thường: solver gốc dùng `softmax(adv + con)` theo thời gian. Runner bỏ softmax và dùng KL đối xứng trung bình theo window (cùng dấu với bản gốc).
- LR cố định như solver gốc.
- Ngưỡng F1 đặt trên validation (`common.results.record_epoch`), không dùng test, không point adjustment.

## Cấu hình theo dataset (`config/<dataset>.conf` gốc)

| Dataset | fr | tr |
|---|---:|---:|
| PSM | 0.1 | 0.65 |
| MSL | 0.4 | 0.55 |
| SMD | 0.2 | 0.05 |

Chung: 1 epoch, batch 64, lr 1e-4, d_model 128, e_layers 3, seq_size 10. Window gốc 100, nhóm dùng 60.

## Chạy
```powershell
python baselines/TFMAE/run.py --dataset PSM --data_path DAMR/data/psm --seed 16
```
Mặc định `--device cuda:0` (tự lùi về CPU nếu không có GPU), `--exp E3` → `results/E3/E3_TFMAE.csv`, `checkpoints/E3/TFMAE/`.
