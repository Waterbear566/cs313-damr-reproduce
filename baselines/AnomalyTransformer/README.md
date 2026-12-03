# Anomaly Transformer

## 1. Giới thiệu

Thư mục này chứa phiên bản **tự triển khai (self-reimplemented)** của mô hình Anomaly Transformer, dựa trên bài báo:

*Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy* (ICLR 2022).

Mô hình được cài đặt trong `model.py`. Runner `run.py` sử dụng triển khai này và tích hợp với pipeline dữ liệu, huấn luyện, đánh giá chung của dự án DAMR. Mã nguồn trong thư mục này không import trực tiếp mô hình từ repository chính thức của tác giả.

## 2. Thành phần chính

Triển khai hiện tại gồm các thành phần:

- **Token Embedding:** ánh xạ chuỗi đa biến vào không gian đặc trưng.
- **Positional Embedding:** bổ sung thông tin vị trí theo thời gian.
- **Anomaly Attention:** tạo Series Association và Gaussian Prior Association.
- **Association Discrepancy:** đo độ khác biệt giữa hai phân phối liên kết bằng KL divergence theo hai chiều.
- **Transformer Encoder:** gồm các lớp attention và feed-forward.
- **Reconstruction:** tái tạo chuỗi đầu vào.
- **Minimax training:** sử dụng hai nhánh loss để tối ưu reconstruction error và association discrepancy theo cơ chế của phương pháp.

Trong `model.py`, ma trận khoảng cách được đăng ký dưới dạng buffer thay vì gắn cứng với CUDA, nhờ đó mô hình có thể chạy trên CPU hoặc CUDA.

## 3. Tính điểm bất thường

Runner tính điểm bất thường theo từng timestep bằng reconstruction error kết hợp với association discrepancy.

Với mỗi timestep, runner cộng các KL divergence giữa Series Association và Prior Association qua các lớp. Sau đó, áp dụng softmax lên giá trị âm của tổng discrepancy và nhân với reconstruction error:

\[
E_t = \operatorname{softmax}(-D_t)\cdot R_t
\]

Trong đó:

- \(R_t\) là reconstruction error tại timestep \(t\).
- \(D_t\) là tổng association discrepancy tại timestep \(t\), được tính từ hai chiều KL divergence qua các lớp attention.
- \(E_t\) là điểm bất thường tại timestep \(t\).

Do giao thức của nhóm đánh giá ở cấp độ cửa sổ, 60 điểm timestep được lấy trung bình để tạo thành một anomaly score cho mỗi cửa sổ:

\[
S_{\text{window}}=\frac{1}{L}\sum_{t=1}^{L}E_t,\qquad L=60
\]

Điểm số lớn hơn thể hiện cửa sổ có mức độ bất thường cao hơn.

## 4. Giao thức thực nghiệm DAMR

Runner sử dụng pipeline dữ liệu và đánh giá chung của dự án với các thiết lập:

| Thành phần | Thiết lập |
|---|---|
| Dataset | PSM, MSL, SMD |
| Window size | 60 timestep |
| Stride | 10 |
| Validation split | 20% |
| Chọn ngưỡng | Phân vị P99 trên validation scores |
| Đơn vị đánh giá | Window-level |
| Point adjustment | Không sử dụng |
| Random seeds | 16, 17, 18 |
| Thiết bị trong lần chạy hiện tại | CPU |

Ngưỡng được xác định từ validation scores. Tập test được dùng để tính các chỉ số đánh giá, không được dùng để chọn ngưỡng, điều chỉnh siêu tham số hoặc dừng huấn luyện sớm.

Các thiết lập dữ liệu và đánh giá trên được chuẩn hóa theo giao thức DAMR của nhóm. Vì vậy, chúng có thể khác với quy trình thực nghiệm trong bài báo và mã nguồn chính thức.

## 5. Siêu tham số theo dataset

Các giá trị mặc định trong runner:

| Dataset | Epochs | Batch size |
|---|---:|---:|
| PSM | 3 | 256 |
| MSL | 3 | 256 |
| SMD | 10 | 256 |

Các tham số mô hình mặc định khác được khai báo trong `run.py`, bao gồm `d_model=512`, `n_heads=8`, `e_layers=3`, `d_ff=512`, `dropout=0.0`, `lr=1e-4`, `k=3.0` và `temperature=50.0`.

## 6. Chạy mô hình

Chạy lệnh từ thư mục gốc repository. Ví dụ với PSM, seed 16 và CPU:

```powershell
python baselines/AnomalyTransformer/run.py `
    --dataset PSM `
    --data_path DAMR/data/psm `
    --seed 16 `
    --device cpu
```

Có thể thay `PSM` bằng `MSL` hoặc `SMD`, đồng thời cập nhật `--data_path` tương ứng với cấu trúc dữ liệu trong repository.

## 7. Đầu ra

Runner ghi kết quả và checkpoint theo giá trị `--exp`:

- CSV kết quả: `results/<EXP>_AnomalyTransformer.csv`
- Checkpoint: `checkpoints/<EXP>/AnomalyTransformer/<DATASET>_seed_<SEED>/model_last.pt`

Mỗi epoch được ghi nhận thông qua `common.results.record_epoch()`.

## 8. Phạm vi và giới hạn tái lập

Đây là phiên bản **tự triển khai** các thành phần mô hình dựa trên phương pháp Anomaly Transformer, sau đó tích hợp và điều chỉnh cho giao thức DAMR của nhóm. Không nên xem kết quả của phiên bản này là bản tái lập nguyên vẹn toàn bộ mã nguồn và quy trình thực nghiệm chính thức của tác giả.

## 9. Tài liệu tham khảo

Xu et al., *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy*, ICLR 2022.

Repository chính thức: https://github.com/thuml/Anomaly-Transformer
