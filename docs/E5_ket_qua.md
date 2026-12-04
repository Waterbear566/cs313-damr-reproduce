# Kết quả E5 – Độ bền với nhiễu Gaussian trên PSM (Hình 5)

Chạy 03/12/2026 trên Kaggle, commit `32eebda` (`notebooks/e5_kaggle_run.ipynb`). Không train lại, trừ DAMR
single-scale (`--msasb_heads=1`, seed 16–18, 40 epoch, siêu tham số như E2). Các model khác chấm lại checkpoint
PSM seed 16–18: DAMR full (E2), DAMR w/o MSASB (E4), Anomaly Transformer, MtsCID, MTGFlow (E3).

- Từng lượt chấm: `results/E5/E5_noise.csv` (epoch cuối), `results/E5/E5_noise_best.csv` (DAMR, epoch `best_test`)
- Tổng hợp: `results/E5/E5_summary.csv`, `results/E5/E5_summary_best.csv` (`python scripts/summarize_e5.py`)
- Hình nhóm và hình bài báo đặt cạnh nhau: `figures/plots/E5_PSM_noise.png`
- Log: `logs/E5_PSM_DAMR_last.log`, `E5_PSM_DAMR_best.log`, `E5_PSM_baselines.log`; môi trường:
  `results/environment/environment_kaggle_E5.txt`
- DAMR single-scale cũng được ghi vào `results/E4/E4_DAMR_ablation.csv` và `E4_summary.csv` (biến thể `single_scale`)

Cách chấm: nhiễu σ·Z cộng sau StandardScaler, cùng một mảng Z cho mọi model và mọi σ; ngưỡng F1 lấy từ validation
sạch. Số bài báo đọc bằng mắt từ Hình 5 (`configs/paper_fig5.csv`, sai số khoảng 0.5 điểm).

## Kiểm tra σ = 0

- Baseline: σ = 0 trùng AUROC đã lưu ở E3 (lệch 0.0000 ở cả 9 lượt).
- DAMR: lệch so với điểm lưu lúc train từ −2.4 đến +2.5 điểm mỗi lượt, vì hai lý do. Một là bước kNN lấy ngẫu
  nhiên 10% đặc trưng (mục 3 phần lưu ý trong `tien_do.md`). Hai là MSASB lấy median theo các mẫu cùng batch
  (mục 18 `code_vs_paper.md`), mà lúc train ngân hàng kNN lấy từ loader có xáo trộn, còn E5 không xáo trộn, nên
  cùng một cửa sổ cho đặc trưng hơi khác. Trung bình 3 seed khớp E2/E4 trong 0.5 điểm (full 64.73 so với 64.87,
  w/o MSASB 64.39 so với 64.24). Trong E5 mọi σ dùng chung một ngân hàng kNN nên so sánh giữa các σ không bị ảnh
  hưởng.

## AUROC (%), mean ± std trên 3 seed, epoch cuối

Δ = AUROC(σ) − AUROC(0).

| Model | σ = 0 | σ = 0.5 | σ = 1 | σ = 1.5 | σ = 2 | Δ ở σ = 2 | Δ bài báo ở σ = 2 |
|---|---|---|---|---|---|---|---|
| DAMR full | 64.73 ± 3.32 | 63.02 ± 6.06 | 62.36 ± 7.65 | 59.55 ± 4.68 | 58.07 ± 5.77 | −6.66 | −1.5 |
| DAMR single-scale | 62.96 ± 4.90 | 62.10 ± 5.86 | 62.49 ± 7.86 | 59.96 ± 5.16 | 57.97 ± 6.32 | −4.99 | −1.5 |
| DAMR w/o MSASB | 64.39 ± 4.16 | 64.50 ± 4.82 | 63.59 ± 7.32 | 60.95 ± 5.51 | 58.45 ± 6.99 | −5.94 | −1.8 |
| Anomaly Transformer | 71.99 ± 0.56 | 66.76 ± 0.53 | 61.87 ± 0.51 | 59.02 ± 0.65 | 56.83 ± 0.70 | −15.16 | −24.5 |
| MtsCID | 70.51 ± 1.39 | 66.36 ± 0.96 | 62.15 ± 0.90 | 59.61 ± 0.44 | 57.41 ± 0.31 | −13.10 | −2.1 |
| MTGFlow | 71.06 ± 2.49 | 66.21 ± 6.98 | 58.13 ± 11.71 | 54.48 ± 13.28 | 52.75 ± 13.98 | −18.31 | −2.3 |

Bài báo ở σ = 0: DAMR full 78.6, single-scale 77.8, w/o MSASB 77.1, AT 69.2, MtsCID 69.6, MTGFlow 75.7.

### DAMR ở epoch `best_test` (bảng phụ)

| Biến thể | σ = 0 | σ = 0.5 | σ = 1 | σ = 1.5 | σ = 2 | Δ ở σ = 2 |
|---|---|---|---|---|---|---|
| full (epoch 1, 1, 3) | 73.44 ± 4.61 | 70.66 ± 3.99 | 62.29 ± 6.07 | 56.66 ± 4.68 | 54.68 ± 5.37 | −18.76 |
| single-scale (1, 1, 4) | 74.10 ± 4.26 | 70.96 ± 3.95 | 62.66 ± 6.29 | 56.73 ± 4.93 | 54.44 ± 5.12 | −19.66 |
| w/o MSASB (1, 1, 8) | 74.41 ± 4.28 | 71.56 ± 4.28 | 64.67 ± 8.09 | 58.48 ± 7.26 | 54.61 ± 5.27 | −19.80 |

## Nhận xét

1. **Không tái hiện được mức AUROC tuyệt đối của Hình 5.** DAMR thấp hơn bài báo 13–15 điểm ngay ở σ = 0 (vấn
   đề đã thấy ở E2, không phải do nhiễu). Ở σ = 0 cả ba baseline đều cao hơn DAMR epoch cuối khoảng 6–7 điểm.
2. **DAMR epoch cuối giảm ít hơn baseline, cùng chiều bài báo.** Từ σ = 0 đến 2, DAMR mất 5–7 điểm, còn AT, MtsCID,
   MTGFlow mất 13–18 điểm. Đến σ ≥ 1 thì DAMR ngang hoặc hơn baseline. Nhưng mức giảm của DAMR vẫn lớn gấp 3–4 lần
   bài báo (−1.5 đến −1.8), và std giữa seed (5–8 điểm) lớn hơn chênh lệch giữa các đường, nên chỉ nói được là
   "xu hướng".
3. **Với `best_test`, DAMR không còn bền hơn.** Các epoch này rơi vào 1–8 (gần khởi tạo, như E4), AUROC sạch cao
   hơn nhưng mất 19–20 điểm ở σ = 2, ngang baseline. Kết luận "DAMR bền với nhiễu" vì vậy phụ thuộc cách chọn epoch.
4. **Bỏ MSASB hay chỉ dùng một thang không làm DAMR kém bền hơn.** Ba đường DAMR gần như trùng nhau (chênh dưới
   2 điểm ở mọi σ, nhỏ hơn std). Bài báo cũng chỉ cho chênh 1–2 điểm, nên không xác nhận được vai trò của MSASB
   với nhiễu; khớp với nhận xét 1 của E4. Lưu ý thêm: code gốc gán ngưỡng của MSASB sai head khi có 6 scale nhưng
   đúng khi chỉ có 1 scale (mục 18 `code_vs_paper.md`), nên so sánh full với single-scale ở đây không chỉ đo số
   scale.
5. **Baseline của nhóm kém bền hơn bài báo, trừ AT.** MtsCID và MTGFlow trong bài báo gần như phẳng (−2 điểm), còn
   ở đây giảm 13–18 điểm. AT giảm ít hơn bài báo (−15 so với −24.5). MTGFlow có std rất lớn vì seed 18 gần như
   không giảm (73.9 → 68.9) còn seed 16, 17 rơi xuống khoảng 44–45, dưới mức đoán ngẫu nhiên.
6. **F1 và flagged rate không dùng được để so độ bền.** Ngưỡng đặt trên validation sạch, nên ở σ ≥ 1.5 baseline gắn
   cờ gần 100% điểm (F1 tiến về mức "báo tất cả là bất thường"). DAMR epoch cuối thì ngược lại, gần như không gắn
   cờ điểm nào ở σ thấp (F1 7–10%). Đây là hệ quả của cách đặt ngưỡng, không phải khác biệt về khả năng phát hiện;
   báo cáo nên dùng AUROC như Hình 5.
