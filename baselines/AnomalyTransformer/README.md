# Anomaly Transformer – CS313 E3b

## Nguồn phương pháp

- Repository gốc: https://github.com/thuml/Anomaly-Transformer @ commit `b0ee470c8012bff857fb600462aec6209c4a18d9`
- Bài báo: *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy*, ICLR 2022.
- Phần triển khai mô hình trong `model.py` được chuyển thể từ kiến trúc gốc: embedding, Anomaly-Attention, Gaussian prior association, Transformer encoder và projection.
- Đây là bản **tự viết lại** (không import code gốc như ba model DCdetector/TFMAE/MtsCID), nên `variant=full` trong CSV nghĩa là "đủ thành phần", không phải "chạy nguyên code gốc".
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
- CSV: `results/E3/E3_AnomalyTransformer.csv` (mặc định `--exp E3`)
- Checkpoint/scores: `checkpoints/E3/AnomalyTransformer/<DATASET>_seed_<SEED>/`

## PSM seed 16

Chạy từ thư mục gốc project:

```powershell
python baselines/AnomalyTransformer/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1 --variant full
```

Chạy thật (epoch/batch tự lấy theo dataset như script gốc):

```powershell
python baselines/AnomalyTransformer/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --variant full
```

Nếu không có CUDA, dùng `--device cpu`.

## Tham số mặc định

| Tham số | Giá trị |
|---|---:|
| learning rate | 1e-4, giảm một nửa sau mỗi epoch như solver gốc (lr, lr, lr/2) |
| epochs | PSM 3, MSL 3, SMD 10 (`scripts/<dataset>.sh` gốc) |
| batch size | 256 (mọi dataset) |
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
