# E6 – MSL t-SNE và PSM projection-head similarity

E6 chỉ chạy inference trên checkpoint E2/E4 đã lưu, **không train lại, không fine-tune và không cập nhật trọng số**.

## Checkpoint và thư mục kết quả

| `--checkpoint-file` | Ý nghĩa | Vai trò | Thư mục kết quả |
|---|---|---|---|
| `model_last.pt` (mặc định) | Epoch cuối | Kết quả chính (quy ước của nhóm) | `results/E6/last/` |
| `model.pt` | Epoch có AUROC test tốt nhất (logic gốc của `DAMR/train.py`) | Bảng phụ | `results/E6/best_test/` |

- `results/E6/best_test/` là lần chạy Kaggle đầu tiên (với `model.pt`). PSM seed 16 dùng checkpoint ở **epoch 1**, nên độ tương đồng giữa các head ở bảng này phần lớn phản ánh trọng số gần khởi tạo.
- `results/E6/last/` chạy trên Kaggle ngày 04/12/2026 với `model_last.pt` (epoch 40 ở mọi checkpoint).
- Đường dẫn trong CSV/JSON là tương đối: checkpoint ghi từ `checkpoints/...`, hình ghi tương đối với thư mục `tsne_msl/`. Các file log giữ nguyên đường dẫn Kaggle như lúc chạy.
- Mỗi dòng kết quả có cột `checkpoint_file` cho biết nó đến từ loại checkpoint nào.

Trong các đường dẫn bên dưới, `<tag>` là `last` hoặc `best_test`.

## Module 1 – t-SNE trên MSL

- So sánh DAMR full từ E2 với `wo_temp_multihead` từ E4 trên MSL.
- Chạy các seed `16, 17, 18`; mỗi seed dùng cặp checkpoint cùng seed và kiểm tra khớp metadata `dataset`, `variant`, `seed` trong `checkpoint["args"]`. Thiếu khóa nào cũng báo lỗi, không bỏ qua.
- Dùng `DAMR/data_loader.py` (`mode="test"`) để tạo test windows, giữ nguyên preprocessing, `win_size` và `step` lấy từ metadata checkpoint; lấy `n_sensor = test_loader.dataset.channels` mà không dựng `train_loader`.
- `DAMR.forward()` trả về danh sách embedding của từng projection head. Script dùng trung bình các head làm embedding cho DAMR full, nhất quán với `get_features()` trong `DAMR/utils.py`; variant `wo_temp_multihead` có một head nên mean chính là embedding head đó.
- Mặc định lấy tối đa 3.000 cửa sổ phân tầng theo nhãn (`--max-points 3000`, `--sample-seed 42`; `--max-points` phải ≥ số lớp). Một tập chỉ số được tạo duy nhất và dùng lại cho mọi seed và cả hai variant.
- Fit t-SNE riêng cho từng model/checkpoint vì không gian latent của các checkpoint không được căn chỉnh. So sánh khả năng tách Normal (`#1f77b4`) / Anomaly (`#d62728`, vẽ đè lên trên) trong từng panel; không so trực tiếp khoảng cách tọa độ giữa hai panel.
- Tính thêm chỉ số tách lớp định lượng `silhouette_score` trên cả embedding gốc (cosine) và tọa độ t-SNE 2D (euclidean).

Đầu ra (trong `results/E6/<tag>/`):
- `tsne_msl/seed_<seed>/E6_MSL_tsne_comparison_seed_<seed>.png`: ảnh so sánh từng seed.
- `tsne_msl/seed_<seed>/{DAMR_full_E2,DAMR_wo_temp_multihead_E4}_coordinates.csv`: tọa độ t-SNE.
- `tsne_msl/E6_MSL_tsne_all_seeds.png`: ảnh gộp dạng lưới cho toàn bộ các seed.
- `tsne_msl/tsne_summary.csv`: bảng tổng hợp silhouette + metadata cho từng seed/model.
- `tsne_msl/tsne_run_manifest.json`: manifest chi tiết.
- `logs/E6_module1_tsne_MSL.log`: log chạy Module 1.

## Module 2 – Cosine similarity giữa các head trên PSM

- Chỉ dùng 10 checkpoint DAMR full từ E2, seed `16–25` (kiểm tra khớp `dataset="PSM"`, `variant="full"`, `seed`, `num_heads=3`).
- Mỗi test window được đưa qua `DAMR.forward()` để lấy ba embedding `[B, D]`.
- Hàm `result()` tính cosine similarity theo từng window cho ba cặp `Head_1-Head_2`, `Head_1-Head_3`, `Head_2-Head_3`, rồi tổng hợp theo từng seed: `mean_cosine_similarity`, `std_within_seed_windows` (`ddof=1`), cùng `mean_cos_normal` và `mean_cos_anomaly`.
- Hàm `save_result()` ghi tăng dần sau mỗi seed vào `result_head_ablation.csv`. Cờ `--resume` dùng để chạy tiếp nếu phiên Kaggle bị ngắt giữa chừng: chỉ giữ dòng cũ thuộc `--seeds` và cùng `--checkpoint-file`, bỏ qua các seed đã đủ 3 cặp.
- Sau khi hoàn tất, hàm `final_result()` chỉ lấy các seed trong `--seeds` với đúng `--checkpoint-file`, tính mean và sample std (`ddof=1`) trên các giá trị mean-cosine của từng cặp (tổng thể, Normal và Anomaly), xuất ra `final_head_ablation.csv`.

Đầu ra (trong `results/E6/<tag>/`):
- `head_similarity_psm/result_head_ablation.csv`: 30 dòng (10 seed × 3 cặp head).
- `head_similarity_psm/final_head_ablation.csv`: 3 dòng, mean ± std giữa 10 seed (tổng thể, Normal, Anomaly).
- `logs/E6_module2_head_similarity_PSM.log`: log chạy Module 2.

## Checkpoint layout

Mặc định tìm các checkpoint sau (có thể truyền root là thư mục repo, `checkpoints/E2`, `checkpoints/E4`, hoặc thư mục chỉ mục/artifact đã giải nén):

```text
checkpoints/E2/MSL_seed_16/saved_models/model_last.pt
checkpoints/E2/PSM_seed_16/saved_models/model_last.pt
checkpoints/E4/MSL_wo_temp_multihead_seed_16/saved_models/model_last.pt
```

Bảng phụ chạy bằng `--checkpoint-file model.pt` (hoặc `CHECKPOINT_FILE=model.pt` với script `.sh`).

## Chạy local / Kaggle

```bash
# Module 1
E2_ROOT=checkpoints/E2 E4_ROOT=checkpoints/E4 \
MSL_DATA_PATH=DAMR/data/msl \
TSNE_SEEDS="16 17 18" bash scripts/run_e6_tsne.sh

# Module 2 (thêm --resume nếu muốn chạy tiếp)
E2_ROOT=checkpoints/E2 PSM_DATA_PATH=DAMR/data/psm \
HEAD_SEEDS="16 17 18 19 20 21 22 23 24 25" \
bash scripts/run_e6_head_similarity.sh

# Bảng phụ với model.pt: thêm CHECKPOINT_FILE=model.pt trước mỗi lệnh trên
```

Mặc định ghi vào `results/E6/<tag>/` (đổi thư mục gốc bằng `OUTPUT_DIR`).

Trên Kaggle (GPU T4), dùng `notebooks/e6_kaggle_run.ipynb`:
1. Kiểm tra GPU T4, cài `lightning`, `timm`, `torchmetrics` (giữ nguyên `torch`/CUDA của Kaggle) và lưu `environment_kaggle.txt`.
2. Copy repository từ `/kaggle/input` sang `/kaggle/working/repo`. Nếu không có repo input thì clone nhánh `main` từ GitHub. Chuẩn hóa line-ending LF cho `scripts/*.sh`.
3. Symlink dữ liệu MSL/PSM vào `DAMR/data/` và kiểm tra bằng `scripts/check_data.py`.
4. Tìm file `CHECKPOINT_FILE` (mặc định `model_last.pt`) của E2/E4 trong `/kaggle/input` và lập chỉ mục symlink theo từng seed vào `/kaggle/working/e6_checkpoints/` (hỗ trợ trường hợp 10 seed PSM nằm ở nhiều dataset/zip khác nhau).
5. Chạy Module 1 và Module 2 với output stream trực tiếp, hiển thị đầy đủ hình ảnh, bảng CSV và nội dung log.
6. Đóng gói `/kaggle/working/results_E6/` thành `/kaggle/working/results_E6_<tag>.zip`. Khi đưa về repo, chép thư mục `results_E6/<tag>/` vào `results/E6/<tag>/`.

## Tái lập và kiểm tra

- Mặc định inference batch size 512; có thể giảm nếu GPU thiếu bộ nhớ.
- Tập cửa sổ t-SNE được lấy mẫu bằng `sample_seed=42`, độc lập với seed checkpoint, để bảo đảm mọi cặp so sánh dùng đúng cùng windows.
- `model.eval()` và `torch.inference_mode()` được dùng khi trích xuất embedding; BatchNorm/Dropout ở chế độ inference.
- `A` được nạp từ checkpoint và truyền vào `forward()` để giữ đúng interface của repo; phiên bản `DAMR.forward()` hiện tại nhận `A` nhưng không sử dụng nó trong thân hàm.
- `AdaptiveTemperature` không tham gia tạo embedding trong `DAMR.forward()`; module này chỉ được dùng trong contrastive loss lúc train. Vì vậy E6 không cần khôi phục hay chạy module temperature.

## Kết quả và nhận xét

Kết quả chính: `results/E6/last/` (chạy Kaggle 04/12/2026, commit `6cc60f1`, mọi checkpoint ở epoch 40). Bảng phụ: `results/E6/best_test/`.

### t-SNE trên MSL (seed 16–18)

`silhouette_embedding` (cosine, trên embedding gốc; càng cao càng tách Normal/Anomaly tốt), mean ± std qua 3 seed:

| Mô hình | `last` (chính) | `best_test` (phụ) |
|---|---|---|
| DAMR full (E2, 3 head) | −0.001 ± 0.070 | −0.007 ± 0.041 |
| w/o α(τ) & MPs (E4, 1 head) | **0.140 ± 0.043** | 0.107 ± 0.012 |

- Bản bỏ temperature và multi-head tách lớp tốt hơn bản full ở **cả 3 seed** và ở cả hai loại checkpoint. Điều này **ngược với Hình 3 của bài báo**, nơi bản full được cho là tách Normal/Anomaly rõ hơn.
- Bản full gần 0, tức trong không gian embedding hai lớp gần như trộn lẫn.
- `silhouette_tsne` (trên tọa độ 2D) âm hoặc gần 0 ở mọi panel, nên nhìn bằng mắt trên hình t-SNE khó thấy tách lớp rõ ở cả hai bản.
- Không phải lỗi code: cả hai bản dùng cùng tập cửa sổ test và cùng cách lấy embedding (trung bình các head, như `get_features()`). Cũng lưu ý điểm bất thường của DAMR là khoảng cách kNN, không trực tiếp là độ tách lớp toàn cục mà silhouette đo, nên silhouette thấp không mâu thuẫn với AUROC.

### Độ tương đồng cosine giữa các head trên PSM (seed 16–25)

| Cặp head | `last` (chính) | `best_test` (phụ) |
|---|---|---|
| Head 1 – Head 2 | 0.003 ± 0.112 | −0.018 ± 0.160 |
| Head 1 – Head 3 | 0.010 ± 0.152 | 0.086 ± 0.062 |
| Head 2 – Head 3 | 0.037 ± 0.085 | 0.012 ± 0.164 |

- Ở epoch cuối, cosine trung bình giữa mọi cặp head gần 0. Trong từng seed giá trị dao động từ −0.22 đến 0.26 và đổi dấu tùy seed, nên không có cặp head nào giống nhau một cách ổn định. Các head cho embedding gần như trực giao, tức đa dạng.
- Giá trị trên cửa sổ Normal và Anomaly gần như bằng nhau, nên độ đa dạng giữa các head không phụ thuộc nhãn.
- Kết quả `best_test` trước đây dùng checkpoint epoch 1–7. Kết luận "các head khác nhau" giờ đứng vững cả ở epoch 40, không còn bị nghi là do trọng số gần khởi tạo.
- Bảng 5 bài báo trên PSM ghi Head 1–2 = 0,44, Head 1–3 = 0,45, Head 2–3 = 0,67 (`configs/paper_table5.csv`). Bài báo không nói tính theo từng cửa sổ hay trên embedding trung bình, nên số của nhóm (tính theo từng cửa sổ, gần 0) có thể không cùng định nghĩa. Bảng đối chiếu: `figures/tables/table5_<sel>.md`, giải thích: `docs/bang_ket_qua.md`.
