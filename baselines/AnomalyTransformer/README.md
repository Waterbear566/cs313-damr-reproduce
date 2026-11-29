# Anomaly Transformer – CS313 E3b

## Nguồn phương pháp

- Repository gốc: https://github.com/thuml/Anomaly-Transformer
- Bài báo: *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy*, ICLR 2022.
- Phần triển khai mô hình trong `model.py` được chuyển thể từ kiến trúc gốc: embedding, Anomaly-Attention, Gaussian prior association, Transformer encoder và projection.
- Lớp khoảng cách được đăng ký bằng `register_buffer` thay vì gọi `.cuda()` cố định để hỗ trợ CPU/CUDA.
- Không sử dụng DataLoader, threshold hoặc point adjustment riêng của repository gốc.

## Tích hợp pipeline nhóm

- Data: `common.data.load_split`
- Window: 60; step: 10
- Validation: 20% train windows theo seed
- Loss: reconstruction MSE + association discrepancy với minimax strategy
- Anomaly score: reconstruction error được điều chỉnh bằng association discrepancy; tổng hợp trung bình theo 60 timestep để tạo 1 score/window.
- Metrics, P99 validation threshold và CSV: `common.results.record_epoch`
- Test không được dùng để chọn epoch hoặc threshold.
- CSV: `results/E3b_AnomalyTransformer.csv` khi chạy với `--exp E3b`
- Checkpoint/scores: `checkpoints/E3b/AnomalyTransformer/<DATASET>_seed_<SEED>/` khi chạy với `--exp E3b`

## PSM seed 16

Chạy từ thư mục gốc project:

```powershell
python baselines/AnomalyTransformer/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1 --exp E3b --variant full
```

Sau khi kiểm tra CPU thành công, có thể chạy cấu hình gốc PSM (3 epochs):

```powershell
python baselines/AnomalyTransformer/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --exp E3b --variant full
```

Nếu không có CUDA, dùng `--device cpu`.

## Tham số mặc định

| Tham số | Giá trị |
|---|---:|
| learning rate | 1e-4 |
| epochs | 3 (PSM script gốc) |
| batch size | 256 (PSM script gốc) |
| k | 3 |
| temperature (scoring) | 50 |
| d_model | 512 |
| heads | 8 |
| encoder layers | 3 |
| d_ff | 512 |
| dropout | 0 |

Cửa sổ được điều chỉnh từ 100 của cấu hình gốc sang 60 theo quy ước chung của nhóm.

## Môi trường

Ghi lại phiên bản thực tế sau khi chạy:

```powershell
python --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```
