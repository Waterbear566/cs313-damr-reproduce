# Bảng 5 tái hiện – Cosine giữa embedding các head trên PSM, selection = `best_test`

Sinh tự động bởi `scripts/make_tables.py` từ `results/E6/best_test/head_similarity_psm/final_head_ablation.csv`.
Mean ± std giữa các seed (16 17 18 19 20 21 22 23 24 25); mỗi seed lấy trung bình trên mọi cửa sổ test. Cột Normal/Anomaly chỉ tính trên cửa sổ có nhãn tương ứng.
Chưa có số bài báo để đối chiếu (Bảng 5 chưa có trong `configs/paper_results.csv`).

| Cặp head | Toàn bộ | Normal | Anomaly |
|---|---|---|---|
| Head 1 – Head 2 | -0.018±0.160 | -0.021±0.166 | -0.012±0.150 |
| Head 1 – Head 3 | 0.086±0.062 | 0.094±0.065 | 0.070±0.059 |
| Head 2 – Head 3 | 0.012±0.164 | 0.012±0.173 | 0.011±0.149 |
