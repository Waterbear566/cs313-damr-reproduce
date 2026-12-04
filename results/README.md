# results/

Kết quả dạng CSV, mỗi thí nghiệm một thư mục. Tên file giữ tiền tố thí nghiệm (`E2_…`) để khi tải riêng một file vẫn biết nó thuộc đâu.

Quy ước chung:
- **File thô** (`<E>_<model>.csv`, `E4_DAMR_ablation.csv`, `E5_noise*.csv`): mỗi dòng là một (model, variant, dataset, seed, noise, epoch). Cột theo schema chung trong `common/results.py`.
- **File tổng hợp** (`<E>_summary*.csv`): mean ± std (ddof = 1) trên seed, sinh bằng `scripts/summarize.py` hoặc `scripts/summarize_e5.py`. Cột `selection` = `last` (epoch cuối, **bảng chính**) hoặc `best_test` (epoch có AUROC test cao nhất, bảng phụ).
- Không sửa tay. Bảng và hình trong `figures/` đều sinh từ các file ở đây.

```
results/
├── E1/            Thống kê dataset (Bảng 1)
├── E2/            DAMR gốc
├── E3/            9 baseline (E3a + E3b)
│   └── audit/     File kiểm tra và bàn giao của E3
├── E4/            Ablation DAMR
├── E5/            Nhiễu Gaussian trên PSM (Hình 5)
├── E6/            t-SNE MSL và độ tương đồng giữa các head PSM
│   ├── last/
│   └── best_test/
└── environment/   pip freeze của môi trường Kaggle
```

## E1 – Thống kê dataset

| File | Nội dung | Dùng cho |
|---|---|---|
| `E1_dataset_stats.csv` | Số chiều, số điểm train/test, tỉ lệ bất thường của PSM, MSL, SMD | Bảng 1 |
| `E1_missing_values_by_feature.csv` | Số NaN theo từng feature (PSM) | Ghi chú tiền xử lý |

## E2 – DAMR gốc

| File | Nội dung | Dùng cho |
|---|---|---|
| `E2_DAMR.csv` | Thô, seed 16–25, mỗi epoch một dòng | |
| `E2_summary.csv` | Tổng hợp seed 16–18 | **Bảng 2, 3, 4** (dòng DAMR full) |
| `E2_summary_10seeds.csv` | Tổng hợp seed 16–25 | Bảng phụ 10 seed |
| `E2_theta.csv` | Ngưỡng tần số θ trích từ checkpoint (`scripts/extract_theta.py`) | Bảng 8 |
| `E2_DAMR_seeds012.csv`, `E2_summary_seeds012.csv` | Seed 0, 1, 2, chạy trước khi đổi quy ước seed | Thí nghiệm phụ: độ nhạy theo seed |

## E3 – Baseline

| File | Nội dung | Dùng cho |
|---|---|---|
| `E3_<Model>.csv` (9 file) | Thô. E3a (DeepSVDD, ALOCC, USAD, GANF, MTGFlow) chỉ có epoch cuối; E3b (Anomaly Transformer, DCdetector, TFMAE, MtsCID) có mọi epoch | |
| `E3_summary.csv` | Tổng hợp E3a + E3b, seed 16–18 | **Bảng 2** |
| `audit/E3a_thresholds_P99.csv` | Ngưỡng P99 từng lượt, số window validation/test, SHA256 score | F1 / flagged rate E3a |
| `audit/E3a_score_audit.csv` | AUROC/AP tính lại từ score đã lưu, khớp 45/45 | Kiểm tra |
| `audit/E3a_run_inventory.csv` | Đường dẫn Drive của 45 lượt E3a | Tra checkpoint |
| `audit/E3a_thresholds_P95_PROPOSED.csv` | Ngưỡng P95 đề xuất, **không dùng** (nhóm đã chốt P99) | Lưu vết |
| `audit/manifest_E3b.csv` | 36 lượt E3b, có SHA256 checkpoint | Tra checkpoint |

Biến thể dùng cho bảng chính của từng baseline: biến `VARIANT` trong `scripts/make_table2.py`.

## E4 – Ablation DAMR

| File | Nội dung | Dùng cho |
|---|---|---|
| `E4_DAMR_ablation.csv` | Thô, 5 biến thể (và `single_scale` của E5) × seed 16–18 | |
| `E4_summary.csv` | Tổng hợp | **Bảng 3, 4** |

## E5 – Nhiễu Gaussian (PSM)

| File | Nội dung | Dùng cho |
|---|---|---|
| `E5_noise.csv` | Thô, checkpoint epoch cuối, DAMR + 3 baseline, σ ∈ {0; 0,5; 1; 1,5; 2} | |
| `E5_summary.csv` | Tổng hợp theo σ | **Hình 5** (`figures/plots/E5_PSM_noise.png`) |
| `E5_noise_best.csv`, `E5_summary_best.csv` | Như trên, DAMR checkpoint `best_test` | Bảng phụ |

## E6 – t-SNE và độ tương đồng giữa các head

Hai thư mục `last/` (chính) và `best_test/` có cùng cấu trúc:

| File | Nội dung | Dùng cho |
|---|---|---|
| `head_similarity_psm/final_head_ablation.csv` | Cosine giữa các cặp head, mean ± std | **Bảng 5** |
| `head_similarity_psm/result_head_ablation.csv` | Từng seed × cặp head | |
| `tsne_msl/tsne_summary.csv` | Silhouette t-SNE | Bảng t-SNE (bổ sung Hình 3) |
| `tsne_msl/E6_MSL_tsne_all_seeds.png` | Hình t-SNE 3 seed (bản sao ở `figures/plots/E6_MSL_tsne_<sel>.png`) | **Hình 3** |
| `tsne_msl/seed_<s>/` | Toạ độ t-SNE và hình từng seed | |
| `tsne_msl/tsne_run_manifest.json`, `logs/` | Cấu hình và log lượt chạy | |

## environment/

`environment_kaggle.txt` (E2–E4), `environment_kaggle_E5.txt`, `environment_kaggle_E6.txt`: danh sách gói lúc chạy trên Kaggle.
