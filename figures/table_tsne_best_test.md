# Silhouette t-SNE trên MSL (bổ sung cho Hình 3), selection = `best_test`

Sinh tự động bởi `scripts/make_tables.py` từ `results/E6/best_test/tsne_msl/tsne_summary.csv`.
Silhouette (cosine) giữa nhãn Normal/Anomaly, mean ± std trên seed 16, 17, 18; càng cao càng tách lớp rõ. In đậm: cao nhất.

| Mô hình | Silhouette (embedding) | Silhouette (t-SNE 2D) |
|---|---|---|
| DAMR | <u>-0.007±0.041</u> | <u>-0.035±0.034</u> |
| w/o α(τ) & MPs | **0.107±0.012** | **-0.032±0.022** |
