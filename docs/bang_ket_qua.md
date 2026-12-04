# Các bảng kết quả theo kiểu bài báo

Cập nhật: 04/12/2026. Tài liệu này mô tả các bảng trong `figures/`: mỗi bảng lấy dữ liệu từ đâu, sinh bằng lệnh gì, đọc thế nào và cần lưu ý gì khi đưa vào báo cáo hay slide. Số liệu chi tiết từng thí nghiệm xem `docs/tong_hop_E1_E6.md`.

## Sinh lại bảng

Chạy từ gốc repo. Không cần GPU, không cần checkpoint, chỉ đọc file CSV đã commit. Riêng Bảng 8 cần chạy `scripts/extract_theta.py` một lần để lấy θ từ checkpoint (xem mục Bảng 8):

```bash
python scripts/make_table2.py   # Bảng 2
python scripts/make_tables.py   # Bảng 1, 3, 4, 5, 8 và bảng silhouette t-SNE
```

Chạy lại sau mỗi lần sửa `results/` hoặc `configs/`. **Không sửa tay** các file trong `figures/tables/table*`, vì lần chạy sau sẽ ghi đè.

## Danh sách bảng

| Bảng bài báo | Nội dung | File trong `figures/` | Dữ liệu của nhóm | Số bài báo |
|---|---|---|---|---|
| Bảng 1 | Thống kê dataset | `table1.{md,tex}` | `results/E1/E1_dataset_stats.csv` | `configs/paper_table1.csv` |
| Bảng 2 | So sánh DAMR với 9 baseline | `table2_<sel>.{md,tex}` | `results/E2/E2_summary.csv`, `results/E3/E3_summary.csv` | `configs/paper_results.csv` |
| Bảng 3 | Ablation MSASB | `table3_<sel>.{md,tex}` | `results/E2/E2_summary.csv`, `results/E4/E4_summary.csv` | `configs/paper_results.csv` |
| Bảng 4 | Ablation adaptive temperature, multi-head | `table4_<sel>.{md,tex}` | như Bảng 3 | `configs/paper_results.csv` |
| Bảng 5 | Độ tương đồng giữa các head trên PSM | `table5_<sel>.{md,tex}` | `results/E6/<sel>/head_similarity_psm/final_head_ablation.csv` | `configs/paper_table5.csv` |
| Bảng 8 | Ngưỡng tần số θ đã học | `table8.{md,tex}` | `results/E2/E2_theta.csv` (từ `scripts/extract_theta.py`) | `configs/paper_table8.csv` |
| Hình 3 (bổ sung) | Silhouette t-SNE trên MSL | `table_tsne_<sel>.{md,tex}` | `results/E6/<sel>/tsne_msl/tsne_summary.csv` | không có, Hình 3 chỉ có hình |
| Hình 5 | Nhiễu Gaussian trên PSM | `E5_PSM_noise.png` | `results/E5/E5_summary.csv` | `configs/paper_fig5.csv` |

`<sel>` là cách chọn checkpoint:

- `last`: epoch cuối. Đây là **bảng chính** dùng trong báo cáo.
- `best_test`: epoch có AUROC test cao nhất, đúng cách code gốc chọn. Cách này nhìn vào tập test nên chỉ dùng làm **bảng phụ**, để giải thích vì sao số bài báo cao hơn.

## Quy ước trình bày

- AUROC theo %, dạng mean ± std. Std là độ lệch chuẩn mẫu (ddof = 1) giữa các seed.
- Bảng 2, 3, 4 dùng seed 16, 17, 18. Bảng 5 dùng 10 seed (16–25). Bảng t-SNE dùng seed 16–18.
- Mỗi cột: **in đậm** là số cao nhất, <u>gạch chân</u> là số cao thứ hai. Thứ hạng xét theo mean đã làm tròn 1 chữ số, nên hai dòng bằng nhau sau khi làm tròn đều được in đậm (ví dụ cột SMD ở Bảng 3).
- Cột SWaT và WADI để "–" vì nhóm không được cấp dữ liệu. Có thể bỏ hai cột này nếu bảng quá rộng.
- File `.md` của Bảng 2, 3, 4 có thêm một bản ghi số bài báo trong ngoặc. Bảng 3, 4 có thêm bảng Δ so với DAMR đầy đủ (Δ của bài báo trong ngoặc). Bảng 1 có thêm bảng đối chiếu với bài báo.
- File `.tex` dùng gói `booktabs`. Caption bằng tiếng Việt nên file báo cáo cần hỗ trợ UTF-8 / tiếng Việt (ví dụ `\usepackage[vietnamese]{babel}`). Nhóm chưa biên dịch thử các file `.tex`.

## Từng bảng

### Bảng 1 – Thống kê dataset

Số chiều, số điểm train và số điểm test của PSM, MSL, SMD **khớp hoàn toàn** với bài báo. Tỉ lệ bất thường khớp sau khi làm tròn (PSM 27,76 so với 27,8; SMD 4,16 so với 4,2), trừ MSL: nhóm tính được 10,53%, bài báo ghi 10,4%. Nhóm đếm số điểm có nhãn 1 trong `MSL_test_label.npy` (7.766 / 73.729). Bài báo không nói cách đếm của họ.

### Bảng 2 – So sánh với baseline

Mỗi baseline lấy đúng biến thể dùng cho bảng chính, khai báo trong biến `VARIANT` của `scripts/make_table2.py`. Riêng DeepSVDD dùng biến thể `upstream_eval_bn`, không lấy `mtgflow_repo_cnn_no_pretrain` (xem `docs/E3a_NHK_README.md`).

| | PSM | MSL | SMD |
|---|---|---|---|
| DAMR, `last` | 64,9 (hạng 6) | 67,6 (hạng 2) | **77,9** (hạng 1) |
| DAMR, `best_test` | **74,6** (hạng 1) | **70,9** (hạng 1) | **79,4** (hạng 1) |
| Cao nhất ở `last` | Anomaly Transformer 72,0 | MTGFlow 68,2 | DAMR 77,9 |
| DAMR trong bài báo | 78,6 | 72,5 | 79,3 |

Kết luận "DAMR đứng đầu" của bài báo chỉ tái hiện được khi chọn epoch theo tập test. Với các baseline E3a, `best_test` trùng `last` vì runner chỉ ghi epoch cuối.

#### Bảng 2 phụ – chọn epoch theo test (`best_test`)

AUROC (%), mean ± std (ddof = 1) trên seed 16, 17, 18; lấy từ `figures/tables/table2_best_test.md`. In đậm: cao nhất; gạch chân: cao thứ hai. Epoch được chọn bằng nhãn test (giống code gốc) nên bảng này **chỉ để tham chiếu**, không thay bảng chính `last`.

| Method | PSM | MSL | SMD |
|---|---|---|---|
| DeepSVDD | 67,5 ± 5,6 | 46,9 ± 2,7 | 74,5 ± 2,1 |
| ALOCC | 49,2 ± 7,3 | 50,8 ± 4,4 | 51,0 ± 4,0 |
| USAD | 63,0 ± 0,1 | 59,7 ± 0,1 | 72,0 ± 0,2 |
| GANF | 68,9 ± 3,2 | 59,7 ± 1,1 | 66,1 ± 1,6 |
| Anomaly Transformer | <u>72,2 ± 0,9</u> | 56,4 ± 0,5 | <u>78,3 ± 0,4</u> |
| DCdetector | 55,8 ± 1,9 | 60,6 ± 3,0 | 49,7 ± 0,8 |
| MTGFlow | 71,1 ± 2,5 | <u>68,2 ± 3,2</u> | 66,0 ± 0,8 |
| TFMAE | 54,3 ± 4,3 | 50,3 ± 4,9 | 64,8 ± 0,7 |
| MtsCID | 70,8 ± 1,3 | 57,1 ± 0,9 | 74,6 ± 0,1 |
| DAMR | **74,6 ± 5,3** | **70,9 ± 2,1** | **79,4 ± 1,2** |

So với `last`, chỉ DAMR, Anomaly Transformer, DCdetector và MtsCID đổi số; các baseline còn lại giống hệt bảng chính. Std của DAMR trên PSM tăng từ 3,8 lên 5,3.

### Bảng 3 – Ablation MSASB

Ở `last`, bỏ MSASB, MSASB(G) hay MSASB(L) làm AUROC lệch bản đầy đủ từ −0,6 đến +0,9 điểm, nhỏ hơn std giữa các seed. Trên MSL, bản bỏ MSASB còn cao nhất (68,5). Trên SMD, mọi biến thể trùng nhau (77,9) vì learning rate SMD là `1e-6`, mô hình gần như không rời điểm khởi tạo. Vì vậy **không tái hiện được** tác dụng của MSASB.

### Bảng 4 – Ablation temperature và multi-head

| Δ so với DAMR đầy đủ | PSM | MSL | SMD |
|---|---|---|---|
| τ = 0,25 cố định, `last` | −1,0 (−1,3) | −1,4 (−4,6) | −0,2 (−0,2) |
| Bỏ cả temperature và multi-head, `last` | −3,3 (−1,0) | −1,7 (−4,9) | +0,1 (−0,2) |

Ở `last`, AUROC giảm cùng chiều với bài báo trên PSM và MSL. Nhưng ở `best_test` trên PSM, hai biến thể (76,0 và 75,9) lại **cao hơn** bản đầy đủ (74,6). Chênh lệch nằm trong khoảng std (3–5 điểm) nên chỉ nên trình bày là xu hướng. Ngoài ra, tham số của adaptive temperature không nằm trong optimizer (`docs/code_vs_paper.md` mục 6), nên phép so sánh thực chất là "τ ngẫu nhiên theo mẫu" với "τ hằng số".

### Bảng 5 – Độ tương đồng giữa các head (PSM)

| Cặp head | Nhóm, `last` | Nhóm, `best_test` | Bài báo |
|---|---|---|---|
| Head 1 – Head 2 | 0,003 ± 0,112 | −0,018 ± 0,160 | 0,44 |
| Head 1 – Head 3 | 0,010 ± 0,152 | 0,086 ± 0,062 | 0,45 |
| Head 2 – Head 3 | 0,037 ± 0,085 | 0,012 ± 0,164 | 0,67 |

- **Cách nhóm tính** (`scripts/e6_head_similarity_psm.py`): với mỗi cửa sổ test, lấy embedding của 3 head, chuẩn hóa L2, tính cosine từng cặp rồi lấy trung bình trên mọi cửa sổ. Sau đó lấy mean ± std trên 10 seed.
- **Bài báo** (mục 4.5) chỉ ghi "head-wise similarity matrix", không nói tính theo từng cửa sổ hay trên embedding trung bình, cũng không ghi số seed và std. Vì vậy hai cột **có thể không cùng định nghĩa**. Không nên kết luận "lệch 0,4 điểm" mà chưa ghi rõ điều này.
- Hai bên cùng kết luận các head **không trùng nhau** (độ tương đồng nhỏ hơn 1). Số của nhóm gần 0 và đổi dấu tùy seed, tức các head còn khác nhau nhiều hơn bài báo mô tả. Bài báo có thêm số trên SWaT (0,67 / 0,51 / 0,35), nhóm không có dữ liệu SWaT.

### Bảng silhouette t-SNE (bổ sung cho Hình 3)

Hình 3 của bài báo chỉ có hình, không có số. Nhóm thêm silhouette (cosine) giữa nhãn Normal và Anomaly để so sánh định lượng. Trên embedding gốc, bản bỏ temperature và multi-head đạt 0,140 ± 0,043 (`last`), còn DAMR đầy đủ chỉ −0,001 ± 0,070. Tức là bản rút gọn tách lớp tốt hơn, **ngược với Hình 3**. Hình t-SNE từng seed nằm ở `results/E6/<sel>/tsne_msl/`.

### Bảng 8 – Ngưỡng tần số θ đã học

θ là `threshold_param` trong MSASB (`DAMR/model.py`), khởi tạo bằng 1,0, mỗi scale phổ một giá trị (6 scale). Bài báo ghi một số cho mỗi dataset nên nhóm lấy trung bình 6 scale. 6 giá trị này gần như bằng nhau (lệch nhau dưới 0,015).

Cách sinh bảng: `scripts/extract_theta.py` đọc θ từ checkpoint E2 và ghi ra `results/E2/E2_theta.csv`, sau đó `make_tables.py` dựng `figures/tables/table8.{md,tex}`. Script đọc thẳng từ file zip output Kaggle và không cần cài PyTorch:

```bash
python scripts/extract_theta.py --zip download/e2_outputs_seeds16-25.zip
```

| | MSL | PSM | SMD |
|---|---|---|---|
| θ nhóm, `last`, seed 16–18 | 0,856 ± 0,003 | 0,934 ± 0,001 | 0,996 ± 0,000 |
| θ nhóm, `last`, seed 16–25 | 0,849 ± 0,009 | 0,935 ± 0,003 | 0,996 ± 0,000 |
| θ bài báo | 0,83 | 0,93 | 0,77 |

- PSM **khớp** bài báo và MSL **gần khớp**. SMD **lệch xa**: 0,996 so với 0,77.
- **θ giảm theo learning rate × số bước, không phản ánh đặc trưng tần số của dataset.** Giới hạn trên của mức giảm là lr × số bước. Số bước = ⌊số cửa sổ train / 512⌋ × 40, vì DataLoader dùng `drop_last=True`.

  | | lr | Số bước | Giảm tối đa (lr × bước) | θ giảm thực tế |
  |---|---|---|---|---|
  | SMD | 1e-6 | ~4.400 | 0,0044 | 0,0044 (100%) |
  | PSM | 1e-4 | 800 | 0,080 | 0,065 (81%) |
  | MSL | 5e-4 | 360 | 0,180 | 0,151 (84%) |

  Mỗi bước Adam đẩy θ đi tối đa khoảng một lần lr. Ở cả 3 dataset, θ giảm gần sát giới hạn đó, nghĩa là gần như mọi bước đều đẩy θ xuống. Với lr = 1e-6 mà tác giả công bố cho SMD (`DAMR/run/run_SMD.sh`), θ không thể xuống tới 0,77 trong 40 epoch. Có thể bài báo đo θ với cấu hình SMD khác code công bố. Đây là suy luận từ số liệu, nhóm chưa kiểm chứng trực tiếp.
- Bài báo (Phụ lục B.1) diễn giải θ khác nhau giữa các dataset là vì "θ thích nghi theo đặc trưng tần số". Số của nhóm cho thấy khác biệt này giải thích được hoàn toàn bằng learning rate và số bước train.
- Với `best_test`, θ gần 1 (PSM 0,997, SMD 0,999) vì checkpoint rơi vào các epoch đầu. MSL đạt 0,936 vì checkpoint rơi vào epoch muộn hơn.

## Bảng bài báo chưa có trong repo

| Bảng / Hình | Lý do |
|---|---|
| Hình 4, Hình 7 (độ nhạy theo số scale, số head, số lớp) | Không nằm trong phạm vi E1–E6 |
| Bảng 6 (thời gian suy luận) | Nhóm chạy trên GPU T4, bài báo dùng A30. `runtime_s` của các runner không cùng định nghĩa nên không so sánh được |
| Bảng 7 (toàn bộ tập train hay lấy mẫu 10% cho kNN) | Code gốc mặc định lấy mẫu 10%, nên mọi số của nhóm ứng với dòng "10% sampling" (PSM 78,5, MSL 72,7, SMD 79,5). Nhóm không chạy dòng "Full training set" |
| Bảng 9 (ablation MSASB, CNN, LSTM) | Không nằm trong phạm vi E4 |

## Thêm hoặc sửa số bài báo

- Bảng 2, 3, 4: sửa `configs/paper_results.csv` (cột `source` ghi "Bảng 2", "Bảng 3", "Bảng 4").
- Bảng 1: sửa `configs/paper_table1.csv`.
- Bảng 5: sửa `configs/paper_table5.csv`.
- Bảng 8: sửa `configs/paper_table8.csv`.

Số Bảng 1, 5, 8 được chép từ bản PDF bài báo trong kỷ yếu KDD '26 (trang 5142, 5144 và 5147).
