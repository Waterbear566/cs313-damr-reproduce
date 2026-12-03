# TFMAE – Baseline

## 1. Giới thiệu

TFMAE (*Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection*) là mô hình phát hiện bất thường trên chuỗi thời gian, được giới thiệu tại ICDE 2024.

- Bài báo: *Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection*.
- Repository chính thức: https://github.com/LMissher/TFMAE

Trong dự án này, runner `run.py` import kiến trúc MTFA và các thành phần liên quan từ mã nguồn gốc được lưu tại `_original_source`. Runner được điều chỉnh để tích hợp với pipeline dữ liệu và đánh giá DAMR của nhóm.

Đây là phiên bản **điều chỉnh dựa trên mã nguồn chính thức (official-source-based adaptation)**, không phải tuyên bố tái lập bit-for-bit toàn bộ thực nghiệm gốc.

## 2. Cấu trúc thư mục

- `run.py`: runner huấn luyện, suy luận và ghi kết quả theo pipeline DAMR.
- `_original_source/`: mã nguồn gốc được sử dụng làm nền tảng cho mô hình.
- `README.md`: mô tả mô hình, giao thức thực nghiệm và các điều chỉnh.

## 3. Giao thức thực nghiệm DAMR

Runner sử dụng pipeline chung của nhóm với các thiết lập:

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

Ngưỡng phát hiện được xác định từ validation scores. Tập test chỉ được dùng để tính các chỉ số đánh giá, không được dùng để lựa chọn ngưỡng hoặc điều chỉnh mô hình.

## 4. Cách tính điểm bất thường (Anomaly Score)

Trong runner của dự án, hàm `score_fn()` tính một anomaly score cho mỗi cửa sổ đầu vào dựa trên symmetric KL divergence giữa Temporal Association và Frequency Association.

Với mỗi lớp, runner chuẩn hóa Frequency Association rồi tính tổng KL divergence theo hai chiều:

\[
D_{\text{sym}} = D_{\mathrm{KL}}(T\|F_{\text{norm}})
+ D_{\mathrm{KL}}(F_{\text{norm}}\|T)
\]

Điểm của một cửa sổ là trung bình các giá trị symmetric KL trên các phần tử của cửa sổ. Sau đó, điểm được lấy trung bình qua các lớp:

\[
S_{\text{window}} =
\frac{1}{N_{\text{layers}}}
\sum_{l=1}^{N_{\text{layers}}}
\operatorname{Mean}\left(D_{\text{sym}}^{(l)}\right)
\]

Trong đó:

- \(T\): Temporal Association.
- \(F_{\text{norm}}\): Frequency Association sau khi chuẩn hóa.
- \(D_{\mathrm{KL}}\): KL divergence.
- \(N_{\text{layers}}\): số lớp được mô hình trả về.

Trong triển khai hiện tại, `score_fn()` **không cộng reconstruction error vào anomaly score** và **không áp dụng softmax theo timestep**. Đây là cách tính điểm cụ thể của adapter trong dự án; cần phân biệt với cách tính điểm được mô tả hoặc sử dụng trong các phiên bản mã nguồn gốc khác.

## 5. Hàm mục tiêu huấn luyện

Runner tính hai thành phần đối kháng từ Temporal Association và Frequency Association:

- `adv`: thành phần KL dùng cho nhánh đối kháng.
- `con`: thành phần KL dùng cho nhánh còn lại.

Loss được tối ưu trong runner:

\[
\mathcal{L} = \text{con} - \text{adv}
\]

Chi tiết phép tính được triển khai trong các hàm `kl_sum()` và `tf_objective()` của `run.py`.

## 6. Siêu tham số theo dataset

Các giá trị mặc định trong runner:

| Tham số | PSM | MSL | SMD |
|---|---:|---:|---:|
| Epochs | 1 | 1 | 1 |
| Batch size | 64 | 64 | 64 |
| Learning rate | 1e-4 | 1e-4 | 1e-4 |
| `d_model` | 128 | 128 | 128 |
| `e_layers` | 3 | 3 | 3 |
| `seq_size` | 10 | 10 | 10 |
| `fr` | 0.1 | 0.4 | 0.2 |
| `tr` | 0.65 | 0.55 | 0.05 |

Các giá trị trên được khai báo trong `presets` của `run.py` và có thể được ghi đè bằng tham số dòng lệnh nếu runner hỗ trợ tham số tương ứng.

## 7. Chạy mô hình

Chạy lệnh từ thư mục gốc repository. Ví dụ với PSM, seed 16 và CPU:

```powershell
python baselines/TFMAE/run.py `
    --dataset PSM `
    --data_path DAMR/data/psm `
    --seed 16 `
    --device cpu
```

Thay dataset và đường dẫn dữ liệu tương ứng khi chạy MSL hoặc SMD.

## 8. Đầu ra

Runner ghi kết quả và checkpoint theo giá trị `--exp`:

- CSV kết quả: `results/<EXP>_TFMAE.csv`
- Checkpoint: `checkpoints/<EXP>/TFMAE/<DATASET>_seed_<SEED>/model_last.pt`

## 9. Phạm vi và giới hạn tái lập

Dự án giữ lại mã nguồn mô hình gốc trong `_original_source`, đồng thời điều chỉnh runner, cách nạp dữ liệu, giao thức validation/test và cách tổng hợp anomaly score để đáp ứng giao thức DAMR.

Đặc biệt, anomaly score trong adapter là trung bình symmetric KL divergence qua các lớp và các phần tử của cửa sổ. Không nên mô tả cách tính điểm này như thể nó hoàn toàn giống cách tính điểm trong repository chính thức.

## 10. Tài liệu tham khảo

*Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection*, ICDE 2024.

Repository chính thức: https://github.com/LMissher/TFMAE
