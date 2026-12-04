# figures/

Bảng và hình dùng cho báo cáo, đều sinh từ `results/` (xem `results/README.md`). Không sửa tay: chạy lại script sẽ ghi đè.

```
figures/
├── tables/   bảng Markdown (.md, có thêm bản kèm số bài báo) và LaTeX (.tex, booktabs)
└── plots/    hình PNG
```

Hậu tố `_last` = checkpoint epoch cuối (**bảng chính**), `_best_test` = epoch có AUROC test cao nhất (bảng phụ, chỉ để tham chiếu).

## tables/

| File | Bảng bài báo | Script |
|---|---|---|
| `table1.{md,tex}` | Bảng 1 – thống kê dataset | `scripts/make_tables.py` |
| `table2_<sel>.{md,tex}` | Bảng 2 – so sánh với 9 baseline | `scripts/make_table2.py` |
| `table3_<sel>.{md,tex}` | Bảng 3 – ablation MSASB | `scripts/make_tables.py` |
| `table4_<sel>.{md,tex}` | Bảng 4 – ablation temperature / multi-head | `scripts/make_tables.py` |
| `table5_<sel>.{md,tex}` | Bảng 5 – độ tương đồng giữa các head (PSM) | `scripts/make_tables.py` |
| `table8.{md,tex}` | Bảng 8 – ngưỡng tần số θ | `scripts/make_tables.py` |
| `table_tsne_<sel>.{md,tex}` | Silhouette t-SNE (bổ sung Hình 3) | `scripts/make_tables.py` |

Sinh lại: `python scripts/make_table2.py && python scripts/make_tables.py`. Giải thích từng bảng: `docs/bang_ket_qua.md`.

## plots/

| File | Hình bài báo | Nguồn |
|---|---|---|
| `E5_PSM_noise.png` | Hình 5 – AUROC theo mức nhiễu | `results/E5/E5_summary.csv` |
| `E6_MSL_tsne_last.png`, `E6_MSL_tsne_best_test.png` | Hình 3 – t-SNE trên MSL | Bản sao của `results/E6/<sel>/tsne_msl/E6_MSL_tsne_all_seeds.png` (do `scripts/e6_tsne_msl.py` vẽ) |
