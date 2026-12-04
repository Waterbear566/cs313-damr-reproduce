# DCdetector – E3b

Bài báo: *DCdetector: Dual Attention Contrastive Representation Learning for Time Series Anomaly Detection* (KDD 2023). Code gốc: https://github.com/DAMO-DI-ML/KDD2023-DCdetector @ commit `9d107cae518ef24ee2eb2ad1b92107cdcd09ea10`

## Nguồn
- `_original_source/` là code gốc của tác giả (model, solver, main). `run.py` import mô hình từ đây, nên `variant=official_source_adapted`.
- Chỉnh sửa trong `_original_source/`: `RevIN` chuyển tham số affine sang device của input thay vì ép `cuda:0` (bản gốc crash khi chạy CPU trên máy có GPU).

## Khác bản gốc (theo protocol chung của nhóm)
- Dữ liệu: `common.data.load_split`, window 60, step 10, validation 20% train theo seed.
- Patch size: PSM `[1,3,5]`, MSL `[3,5]` như script gốc; SMD gốc `[5,7]` không chia hết 60 nên dùng `[5]`.
- Điểm bất thường: solver gốc dùng `softmax(-series_loss - prior_loss)` theo thời gian (KL càng nhỏ càng bất thường). Runner bỏ softmax (trung bình softmax theo thời gian là hằng số) và dùng `-KL đối xứng` trung bình theo window, giữ đúng thứ hạng.
- LR giảm một nửa sau mỗi epoch như `adjust_learning_rate` gốc: 3 epoch chạy ở lr, lr, lr/2.
- Ngưỡng F1 đặt trên validation (`common.results.record_epoch`), không dùng test, không point adjustment.

## Cấu hình theo dataset (`scripts/<dataset>.sh` gốc)

| Dataset | epoch | batch | patch size | window gốc |
|---|---:|---:|---|---:|
| PSM | 3 | 256 | [1,3,5] | 60 |
| MSL | 3 | 64 | [3,5] | 90 |
| SMD | 2 | 256 | [5] (gốc [5,7]) | 105 |

Chung: lr 1e-4, d_model 256, e_layers 3, n_heads 1, d_ff 512. Window dùng 60 theo protocol nhóm. Bản gốc early stop theo loss trên tập test; nhóm bỏ bước này và chạy đủ số epoch trên.

## Chạy
```powershell
python baselines/DCdetector/run.py --dataset PSM --data_path DAMR/data/psm --seed 16
```
Mặc định `--device cuda:0` (tự lùi về CPU nếu không có GPU), `--exp E3` → `results/E3/E3_DCdetector.csv`, `checkpoints/E3/DCdetector/`. Cần `einops`.
