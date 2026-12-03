# E6 – MSL t-SNE và PSM projection-head similarity

E6 chỉ chạy inference trên checkpoint E2/E4 đã lưu, **không train lại, không fine-tune và không cập nhật trọng số**.

## Module 1 – t-SNE trên MSL

- So sánh DAMR full từ E2 với `wo_temp_multihead` từ E4 trên MSL.
- Chạy các seed `16, 17, 18`; mỗi seed dùng cặp checkpoint cùng seed và kiểm tra khớp metadata `dataset`, `variant`, `seed` trong `checkpoint["args"]`.
- Dùng `DAMR/data_loader.py` (`mode="test"`) để tạo test windows, giữ nguyên preprocessing, `win_size` và `step` lấy từ metadata checkpoint; lấy `n_sensor = test_loader.dataset.channels` mà không dựng `train_loader`.
- `DAMR.forward()` trả về danh sách embedding của từng projection head. Script dùng trung bình các head làm embedding cho DAMR full, nhất quán với `get_features()` trong `DAMR/utils.py`; variant `wo_temp_multihead` có một head nên mean chính là embedding head đó.
- Mặc định lấy tối đa 3.000 cửa sổ phân tầng theo nhãn (`--max-points 3000`, `--sample-seed 42`). Một tập chỉ số được tạo duy nhất và dùng lại cho mọi seed và cả hai variant.
- Fit t-SNE riêng cho từng model/checkpoint vì không gian latent của các checkpoint không được căn chỉnh. So sánh khả năng tách Normal (`#1f77b4`) / Anomaly (`#d62728`, vẽ đè lên trên) trong từng panel; không so trực tiếp khoảng cách tọa độ giữa hai panel.
- Tính thêm chỉ số tách lớp định lượng `silhouette_score` trên cả embedding gốc (cosine) và tọa độ t-SNE 2D (euclidean).

Đầu ra:
- `results_E6/tsne_msl/seed_<seed>/E6_MSL_tsne_comparison_seed_<seed>.png`: ảnh so sánh từng seed.
- `results_E6/tsne_msl/seed_<seed>/{DAMR_full_E2,DAMR_wo_temp_multihead_E4}_coordinates.csv`: tọa độ t-SNE.
- `results_E6/tsne_msl/E6_MSL_tsne_all_seeds.png`: ảnh gộp dạng lưới cho toàn bộ các seed.
- `results_E6/tsne_msl/tsne_summary.csv`: bảng tổng hợp silhouette + metadata cho từng seed/model.
- `results_E6/tsne_msl/tsne_run_manifest.json`: manifest chi tiết.
- `results_E6/logs/E6_module1_tsne_MSL.log`: log chạy Module 1.

## Module 2 – Cosine similarity giữa các head trên PSM

- Chỉ dùng 10 checkpoint DAMR full từ E2, seed `16–25` (kiểm tra khớp `dataset="PSM"`, `variant="full"`, `seed`, `num_heads=3`).
- Mỗi test window được đưa qua `DAMR.forward()` để lấy ba embedding `[B, D]`.
- Hàm `result()` tính cosine similarity theo từng window cho ba cặp `Head_1-Head_2`, `Head_1-Head_3`, `Head_2-Head_3`, rồi tổng hợp theo từng seed: `mean_cosine_similarity`, `std_within_seed_windows` (`ddof=1`), cùng `mean_cos_normal` và `mean_cos_anomaly`.
- Hàm `save_result()` ghi tăng dần sau mỗi seed vào `result_head_ablation.csv`. Hỗ trợ cờ `--resume` để chạy tiếp nếu phiên Kaggle bị ngắt giữa chừng (bỏ qua các seed đã đủ 3 cặp).
- Sau khi hoàn tất 10 seed, hàm `final_result()` tính mean và sample std (`ddof=1`) trên 10 giá trị mean-cosine của từng cặp (tổng thể, Normal và Anomaly), xuất ra `final_head_ablation.csv`.

Đầu ra:
- `results_E6/head_similarity_psm/result_head_ablation.csv`: 30 dòng (10 seed × 3 cặp head).
- `results_E6/head_similarity_psm/final_head_ablation.csv`: 3 dòng, mean ± std giữa 10 seed (tổng thể, Normal, Anomaly).
- `results_E6/logs/E6_module2_head_similarity_PSM.log`: log chạy Module 2.

## Checkpoint layout

Mặc định tìm các checkpoint sau (có thể truyền root là thư mục repo, `checkpoints/E2`, `checkpoints/E4`, hoặc thư mục chỉ mục/artifact đã giải nén):

```text
checkpoints/E2/MSL_seed_16/saved_models/model.pt
checkpoints/E2/PSM_seed_16/saved_models/model.pt
checkpoints/E4/MSL_wo_temp_multihead_seed_16/saved_models/model.pt
```

`model.pt` là checkpoint tại epoch có test AUROC tốt nhất theo logic của `DAMR/train.py`. Có thể chọn `model_last.pt` bằng `--checkpoint-file model_last.pt`.

## Chạy local / Kaggle

```bash
# Module 1
E2_ROOT=checkpoints/E2 E4_ROOT=checkpoints/E4 \
MSL_DATA_PATH=DAMR/data/msl OUTPUT_DIR=results_E6 \
TSNE_SEEDS="16 17 18" bash scripts/run_e6_tsne.sh

# Module 2 (thêm --resume nếu muốn chạy tiếp)
E2_ROOT=checkpoints/E2 PSM_DATA_PATH=DAMR/data/psm \
OUTPUT_DIR=results_E6 HEAD_SEEDS="16 17 18 19 20 21 22 23 24 25" \
bash scripts/run_e6_head_similarity.sh
```

Trên Kaggle (GPU T4), dùng `notebooks/e6_kaggle_run.ipynb`:
1. Kiểm tra GPU T4, cài `lightning`, `timm`, `torchmetrics` (giữ nguyên `torch`/CUDA của Kaggle) và lưu `environment_kaggle.txt`.
2. Copy repository từ `/kaggle/input` sang `/kaggle/working/repo` (fallback clone GitHub nếu không có repo input), chuẩn hóa line-ending LF cho `scripts/*.sh`.
3. Symlink dữ liệu MSL/PSM vào `DAMR/data/` và kiểm tra bằng `scripts/check_data.py`.
4. Tự động giải nén artifact ZIP E2/E4 và lập chỉ mục symlink theo từng seed vào `/kaggle/working/e6_checkpoints/` (hỗ trợ trường hợp 10 seed PSM nằm ở nhiều dataset/zip khác nhau).
5. Chạy Module 1 và Module 2 với output stream trực tiếp, hiển thị đầy đủ hình ảnh, bảng CSV và nội dung log.
6. Đóng gói toàn bộ `results_E6/` (kèm `results_E6/logs/`) thành `/kaggle/working/results_E6.zip`.

## Tái lập và kiểm tra

- Mặc định inference batch size 512; có thể giảm nếu GPU thiếu bộ nhớ.
- Tập cửa sổ t-SNE được lấy mẫu bằng `sample_seed=42`, độc lập với seed checkpoint, để bảo đảm mọi cặp so sánh dùng đúng cùng windows.
- `model.eval()` và `torch.inference_mode()` được dùng khi trích xuất embedding; BatchNorm/Dropout ở chế độ inference.
- `A` được nạp từ checkpoint và truyền vào `forward()` để giữ đúng interface của repo; phiên bản `DAMR.forward()` hiện tại nhận `A` nhưng không sử dụng nó trong thân hàm.
- `AdaptiveTemperature` không tham gia tạo embedding trong `DAMR.forward()`; module này chỉ được dùng trong contrastive loss lúc train. Vì vậy E6 không cần khôi phục hay chạy module temperature.
