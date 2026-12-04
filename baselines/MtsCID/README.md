# MtsCID – E3b

Bài báo: *Multivariate Time Series Anomaly Detection by Capturing Coarse-Grained Intra- and Inter-Variate Dependencies* (arXiv 2501.16364). Code gốc: https://github.com/ilwoof/MtsCID @ commit `5f94a7e4cdff83fddfeca28c2ba596e3e4d2cac1`

## Nguồn
- `_original_source/` là code gốc của tác giả. `run.py` import `TransformerVar`, `GatheringLoss`, `EntropyLoss`, `PolynomialDecayLR` từ đây, nên `variant=official_source_adapted`.
- Chỉnh sửa trong `_original_source/`: `PolynomialDecayLR` không truyền `verbose` cho `_LRScheduler` (PyTorch mới không còn nhận).
- `utils/dataplot.py` không có trong bản port; runner thay bằng shim rỗng (chỉ dùng để vẽ, không ảnh hưởng forward).

## Cấu hình
- Theo mặc định `main.py` gốc: 20 epoch, batch 64, `branch*_match_dimension='first'`, `temperature=0.1`, `peak_lr=2e-3`, `end_lr=5e-5`, `weight_decay=5e-5`, `alpha=1.0`.
- Learning rate: solver gốc tạo `PolynomialDecayLR` nhưng không gọi `scheduler.step()`, nên lr giữ ≈ `peak_lr` suốt quá trình train. Runner làm giống vậy.
- `d_model` = số sensor như `test.sh` gốc (PSM 25, MSL 55, SMD 38), trừ khi truyền `--d_model`.
- Điểm bất thường giống `solver.test()` gốc với `aggregation='normal_mean'`: `mean_C(MSE) * softmax(gathering_loss / temperature)` theo thời gian, rồi trung bình theo window.

## Khác bản gốc (theo protocol chung của nhóm)
- Dữ liệu: `common.data.load_split`, window 60 (gốc 100), step 10, validation 20% train theo seed.
- Bản gốc early stop theo loss validation (patience 10); nhóm chạy đủ 20 epoch và ghi mọi epoch, báo cáo epoch cuối.
- Ngưỡng F1 đặt trên validation (`common.results.record_epoch`), không dùng test, không point adjustment.

## Chạy
```powershell
python baselines/MtsCID/run.py --dataset PSM --data_path DAMR/data/psm --seed 16
```
Mặc định `--device cuda:0` (tự lùi về CPU nếu không có GPU), `--exp E3` → `results/E3/E3_MtsCID.csv`, `checkpoints/E3/MtsCID/`. Cần `einops`.
