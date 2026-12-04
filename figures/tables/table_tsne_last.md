# Silhouette t-SNE trên MSL (bổ sung cho Hình 3), selection = `last`

Sinh tự động bởi `scripts/make_tables.py` từ `results/E6/last/tsne_msl/tsne_summary.csv`.
Silhouette (cosine) giữa nhãn Normal/Anomaly, mean ± std trên seed 16, 17, 18; càng cao càng tách lớp rõ. In đậm: cao nhất.

| Mô hình | Silhouette (embedding) | Silhouette (t-SNE 2D) |
|---|---|---|
| DAMR | <u>-0.001±0.070</u> | **-0.025±0.052** |
| w/o α(τ) & MPs | **0.140±0.043** | <u>-0.056±0.011</u> |
