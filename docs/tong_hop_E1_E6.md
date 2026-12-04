# Tổng hợp kết quả E1–E6

Cập nhật: 04/12/2026. Tài liệu này tóm tắt những gì repo đã làm cho 6 thí nghiệm, số chính và các điểm cần lưu ý khi viết báo cáo. Chi tiết từng thí nghiệm nằm ở các file được dẫn trong mỗi mục.

## Tổng quan

| Mã | Thí nghiệm | Đối chiếu với bài báo | Số lượt train | Kết quả |
|---|---|---|---|---|
| E1 | Thống kê dataset | Bảng 1 | 0 | `results/E1/E1_*.csv` |
| E2 | DAMR gốc, 3 dataset × 10 seed (16–25) | Bảng 2 | 30 | `results/E2/E2_*.csv` |
| E3a | 5 baseline nhóm A × 3 dataset × 3 seed | Bảng 2 | 45 | `results/E3/E3_*.csv`, `results/E3/E3_summary.csv` |
| E3b | 4 baseline nhóm B × 3 dataset × 3 seed | Bảng 2 | 36 | `results/E3/E3_*.csv`, `results/E3/E3_summary.csv` |
| E4 | Ablation DAMR, 5 biến thể × 3 dataset × 3 seed | Bảng 3, 4 | 45 | `results/E4/E4_*.csv` |
| E5 | Nhiễu Gaussian trên PSM | Hình 5 | 3 | `results/E5/E5_*.csv`, `figures/plots/E5_PSM_noise.png` |
| E6 | t-SNE trên MSL, độ tương đồng giữa các head trên PSM | Hình 3, Bảng 5 | 0 | `results/E6/` |

- Tổng cộng **159 lượt train**, chưa tính 9 lượt phụ E2 seed 0–2. E5, E6 chủ yếu nạp lại checkpoint có sẵn để chấm điểm; riêng 3 lượt E5 là train thêm biến thể DAMR single-scale.
- **Quy ước báo cáo:**
  - Seed chung: 16, 17, 18.
  - Kết quả chính lấy **epoch cuối** (`last`, `model_last.pt`).
  - Epoch được chọn theo AUROC trên tập test (`best_test`, `model.pt`, đúng cách code gốc làm) chỉ để ở bảng phụ.
  - F1 và flagged rate tính theo ngưỡng P99 của điểm bất thường trên tập validation.
- Mọi số AUROC trong tài liệu này tính theo %. Số bài báo ghi trong ngoặc hoặc ở cột riêng (lấy từ `configs/paper_results.csv` và `configs/paper_fig5.csv`).
- Checkpoint và output Kaggle ở Drive chung: `checkpoints/E2/e2_outputs_seeds16-25.zip`, `checkpoints/E3/` (E3a, E3b kèm manifest), `checkpoints/E4/e4_outputs.zip`, `checkpoints/E5/` (`e5_outputs.zip`, `e5_inputs_PSM.zip`), `checkpoints/E6/e6_outputs.zip`.

**Bảng trình bày theo kiểu bài báo** (mean ± std, in đậm cao nhất, gạch chân cao thứ hai; Markdown và LaTeX trong `figures/`):

| Lệnh | Bảng bài báo | File |
|---|---|---|
| `python scripts/make_tables.py` | Bảng 1 | `table1.{md,tex}` |
| | Bảng 3, 4 (kèm số bài báo và Δ so với bản full) | `table3_<sel>`, `table4_<sel>` |
| | Bảng 5 | `table5_<sel>` |
| | Bảng 8 (cần chạy `scripts/extract_theta.py` trước) | `table8` |
| | Hình 3 (silhouette t-SNE, bổ sung) | `table_tsne_<sel>` |
| `python scripts/make_table2.py` | Bảng 2 | `table2_<sel>` |

`<sel>` là `last` (chính) hoặc `best_test` (phụ). Mô tả chi tiết từng bảng: `docs/bang_ket_qua.md`.

## E1 – Thống kê dataset (Bảng 1)

File: `results/E1/E1_dataset_stats.csv`, `results/E1/E1_missing_values_by_feature.csv`.

| Dataset | Số điểm train | Số điểm test | Số feature | Tỉ lệ bất thường (test) |
|---|---|---|---|---|
| PSM | 132.481 | 87.841 | 25 | 27,8% |
| MSL | 58.317 | 73.729 | 55 | 10,5% |
| SMD | 708.405 | 708.420 | 38 | 4,2% |

Tập train của PSM có 4.195 giá trị NaN, nằm ở 12 feature. Tập test của cả 3 dataset không có NaN.

## E2 – DAMR gốc (Bảng 2)

File: `results/E2/E2_DAMR.csv` (từng epoch), `E2_summary.csv` (bảng chính, seed 16–18), `E2_summary_10seeds.csv` (seed 16–25), `E2_summary_seeds012.csv` (thí nghiệm phụ).

AUROC, mean ± std trên seed 16–18:

| Cách chọn checkpoint | MSL | PSM | SMD |
|---|---|---|---|
| Epoch cuối (chính) | 67,6 ± 0,9 | 64,9 ± 3,8 | 77,9 ± 2,1 |
| `best_test` (phụ) | 70,9 ± 2,1 | 74,6 ± 5,4 | 79,4 ± 1,2 |
| Bài báo | 72,5 | 78,6 | 79,3 |

- SMD tái hiện được số bài báo. MSL thấp hơn bài báo 1,6 điểm (`best_test`) đến 4,9 điểm (epoch cuối).
- PSM lệch nhiều nhất (−13,7 điểm ở epoch cuối). AUROC cao nhất thường rơi vào epoch 1–3, sau đó giảm dần tới epoch 40. Vì code gốc lưu checkpoint theo AUROC test, số `best_test` thực chất là chọn mô hình trên tập test.
- Với đủ 10 seed (16–25), kết luận không đổi: epoch cuối MSL 69,6, PSM 65,4, SMD 78,1.

## E3 – Baseline (Bảng 2)

File: `results/E3/E3_<Model>.csv`, bảng gộp `results/E3/E3_summary.csv`. Hướng dẫn và bàn giao: `docs/E3a_NHK_README.md`, `docs/E3a_ban_giao.md`, `docs/E3b_huong_dan_ket_qua.md`.

- **E3a** (45 lượt): DeepSVDD, ALOCC, USAD, GANF, MTGFlow.
- **E3b** (36 lượt): Anomaly Transformer, DCdetector, TFMAE, MtsCID.

AUROC epoch cuối, trung bình seed 16–18, số bài báo trong ngoặc. Số in đậm là cao nhất cột theo số của nhóm.

| Mô hình | MSL | PSM | SMD |
|---|---|---|---|
| **DAMR (E2)** | 67,6 (72,5) | 64,9 (78,6) | **77,9** (79,3) |
| MTGFlow | **68,2** (67,8) | 71,1 (75,7) | 66,0 (66,9) |
| Anomaly Transformer | 55,3 (59,1) | **72,0** (69,2) | 76,7 (77,2) |
| MtsCID | 56,9 (57,9) | 70,5 (69,6) | 73,4 (73,8) |
| GANF | 59,7 (60,8) | 68,9 (72,5) | 66,1 (68,7) |
| USAD | 59,7 (58,5) | 63,0 (70,2) | 72,0 (75,4) |
| DeepSVDD | 46,9 (52,9) | 67,5 (75,1) | 74,5 (77,6) |
| DCdetector | 54,2 (58,7) | 55,8 (58,1) | 49,6 (50,2) |
| TFMAE | 50,3 (55,3) | 54,3 (58,6) | 64,8 (64,8) |
| ALOCC | 50,8 (57,3) | 49,2 (68,9) | 51,0 (58,3) |

- DeepSVDD dùng biến thể `upstream_eval_bn` (bảng chính, xem `docs/E3a_NHK_README.md`). Bản trước của bảng này lấy trung bình gộp cả biến thể tham khảo `mtgflow_repo_cnn_no_pretrain` nên ra 50,5 / 56,1 / 74,8.
- Phần lớn baseline nằm trong khoảng vài điểm so với bài báo. Lệch lớn: ALOCC (PSM −19,7), DeepSVDD (PSM −7,6), USAD (PSM −7,2).
- Ở epoch cuối, DAMR **không đứng đầu trên PSM**: xếp thứ 6, sau Anomaly Transformer, MTGFlow, MtsCID, GANF và DeepSVDD. Trên MSL, DAMR đứng thứ hai, chỉ ngang MTGFlow. DAMR chỉ đứng đầu trên SMD.
- Bảng trình bày giống Bảng 2 bài báo (mean ± std, in đậm và gạch chân): `python scripts/make_table2.py` sinh ra `figures/tables/table2_last.{md,tex}` (chính) và `figures/tables/table2_best_test.{md,tex}` (phụ). Với `best_test`, DAMR đứng đầu cả 3 dataset (PSM 74,6, MSL 70,9, SMD 79,4).

## E4 – Ablation DAMR (Bảng 3, 4)

File: `results/E4/E4_DAMR_ablation.csv`, `results/E4/E4_summary.csv`. Nhận xét đầy đủ: `docs/E4_ket_qua.md`.

AUROC epoch cuối, mean ± std trên seed 16–18, số bài báo trong ngoặc:

| Biến thể | MSL | PSM | SMD |
|---|---|---|---|
| Full (E2) | 67,6 ± 0,9 (72,5) | 64,9 ± 3,8 (78,6) | 77,9 ± 2,1 (79,3) |
| w/o MSASB | 68,5 ± 0,4 (71,6) | 64,2 ± 3,6 (78,4) | 77,9 ± 2,1 (79,1) |
| w/o MSASB(G) | 68,1 ± 1,4 (70,4) | 65,1 ± 4,9 (77,9) | 77,9 ± 2,1 (79,2) |
| w/o MSASB(L) | 67,7 ± 0,6 (71,1) | 64,4 ± 4,1 (78,5) | 77,9 ± 2,1 (79,2) |
| w/o α(τ) (τ = 0,25 cố định) | 66,2 ± 1,7 (67,9) | 63,9 ± 3,2 (77,3) | 77,7 ± 2,6 (79,1) |
| w/o α(τ) & MPs (bỏ cả multi-head) | 65,9 ± 1,7 (67,6) | 61,5 ± 4,1 (77,6) | 78,0 ± 2,4 (79,1) |

- **MSASB gần như không có tác dụng:** bỏ MSASB (cả hai nhánh, chỉ nhánh G hay chỉ nhánh L) lệch bản full dưới 1 điểm, nhỏ hơn std giữa các seed, và dấu không ổn định.
- **Trên SMD mọi biến thể trùng bản full.** Learning rate SMD là `1e-6` nên mô hình gần như không rời điểm khởi tạo.
- **Bỏ temperature và multi-head** giảm rõ nhất (MSL −1,7, PSM −3,4), cùng chiều với bài báo. Với 3 seed, chênh lệch này vẫn chưa vượt rõ std, nên chỉ nên trình bày là xu hướng.
- Tham số của adaptive temperature không được đưa vào optimizer (`docs/code_vs_paper.md` mục 6), nên biến thể τ cố định thực chất so "τ ngẫu nhiên theo mẫu" với "τ hằng số", không phải "τ học được" với "τ cố định".

## E5 – Nhiễu Gaussian trên PSM (Hình 5)

File: `results/E5/E5_noise.csv`, `E5_summary.csv` (epoch cuối), `E5_noise_best.csv`, `E5_summary_best.csv` (DAMR `best_test`), hình `figures/plots/E5_PSM_noise.png`. Nhận xét đầy đủ: `docs/E5_ket_qua.md`.

Thêm nhiễu Gaussian với độ lệch chuẩn σ ∈ {0; 0,5; 1; 1,5; 2} vào tập test PSM rồi chấm lại bằng checkpoint có sẵn. Bảng dưới là mức thay đổi AUROC so với σ = 0, số bài báo (đọc từ Hình 5) trong ngoặc:

| Mô hình | σ = 0,5 | σ = 1 | σ = 1,5 | σ = 2 |
|---|---|---|---|---|
| **DAMR full** | −1,7 (−1,3) | −2,4 (−1,7) | −5,2 (−1,8) | **−6,7** (−1,5) |
| DAMR single-scale | −0,9 (−1,9) | −0,5 (−1,5) | −3,0 (−2,1) | −5,0 (−1,5) |
| DAMR w/o MSASB | +0,1 (−1,6) | −0,8 (−2,0) | −3,4 (−2,4) | −5,9 (−1,8) |
| MtsCID | −4,2 (−3,5) | −8,4 (−2,5) | −10,9 (−5,1) | −13,1 (−2,1) |
| Anomaly Transformer | −5,2 (−0,1) | −10,1 (−5,4) | −13,0 (−17,0) | −15,2 (−24,5) |
| MTGFlow | −4,8 (−0,2) | −12,9 (−2,3) | −16,6 (−2,4) | −18,3 (−2,3) |

- **DAMR chịu nhiễu tốt nhất** trong 4 mô hình, đúng xu hướng bài báo. Tuy vậy mức giảm của nhóm lớn hơn bài báo: −6,7 so với −1,5 ở σ = 2.
- Ba bản DAMR (full, single-scale, w/o MSASB) giảm gần như nhau, nên không thấy MSASB hay đa scale giúp chống nhiễu.
- MTGFlow giảm mạnh hơn hẳn bài báo (−18,3 so với −2,3 ở σ = 2).
- E5 dùng một ngân hàng kNN cố định cho mọi σ, nên so sánh giữa các mức σ không bị ảnh hưởng bởi phần ngẫu nhiên khi chấm điểm. Ở σ = 0, kết quả Anomaly Transformer, MtsCID và MTGFlow trùng E3 ở cả 9 lượt.

## E6 – t-SNE và độ tương đồng giữa các head (Hình 3, Bảng 5)

File: `results/E6/last/` (chính), `results/E6/best_test/` (phụ). Nhận xét đầy đủ: `docs/E6_README.md`.

**t-SNE trên MSL (seed 16–18).** So DAMR full (E2) với bản bỏ temperature và multi-head (E4). Chỉ số là silhouette (cosine) trên embedding, càng cao thì Normal và Anomaly càng tách rõ:

| Mô hình | Epoch cuối (chính) | `best_test` (phụ) |
|---|---|---|
| DAMR full | −0,001 ± 0,070 | −0,007 ± 0,041 |
| w/o α(τ) & MPs | **0,140 ± 0,043** | 0,107 ± 0,012 |

Bản bỏ temperature và multi-head tách lớp tốt hơn bản full ở cả 3 seed và cả hai loại checkpoint. Kết quả **ngược với Hình 3 của bài báo**.

**Độ tương đồng cosine giữa các head trên PSM (seed 16–25):**

| Cặp head | Epoch cuối (chính) | `best_test` (phụ) |
|---|---|---|
| Head 1 – Head 2 | 0,003 ± 0,112 | −0,018 ± 0,160 |
| Head 1 – Head 3 | 0,010 ± 0,152 | 0,086 ± 0,062 |
| Head 2 – Head 3 | 0,037 ± 0,085 | 0,012 ± 0,164 |

- Cosine giữa mọi cặp head gần 0 và đổi dấu tùy seed, tức các head cho embedding khác nhau rõ. Kết luận này đúng cả ở epoch 40, không phải do trọng số gần khởi tạo.
- Bảng 5 bài báo trên PSM ghi 0,44 / 0,45 / 0,67 (`configs/paper_table5.csv`), cao hơn nhiều so với số của nhóm. Tuy vậy bài báo không nói cách tính, nên hai bên có thể không cùng định nghĩa (xem `docs/bang_ket_qua.md`). Cả hai cùng kết luận các head không trùng nhau.

## Điểm cần lưu ý khi viết báo cáo

Chi tiết ở `docs/code_vs_paper.md`.

1. **Code gốc chọn checkpoint theo AUROC trên tập test.** Đây là lý do nhóm báo cáo epoch cuối làm kết quả chính. Khoảng cách giữa `best_test` và epoch cuối lớn nhất ở PSM (≈ 10 điểm).
2. **Tham số adaptive temperature không được học**, vì không nằm trong optimizer.
3. **Điểm bất thường** trong code là khoảng cách L2 bình phương tới láng giềng gần nhất. Bài báo mô tả là 1 − cosine.
4. **Chấm lại cùng một checkpoint cho điểm hơi khác nhau** (tới khoảng ±2,5 điểm AUROC trên PSM), vì bước kNN lấy ngẫu nhiên 10% đặc trưng và MSASB lấy median theo các mẫu cùng batch.
5. Hai kết quả ngược hoặc không xác nhận bài báo: MSASB không cho thấy tác dụng (E4, E5), và t-SNE ngược Hình 3 (E6).
