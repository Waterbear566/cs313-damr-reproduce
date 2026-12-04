# Bảng 5 tái hiện – Cosine giữa embedding các head trên PSM, selection = `last`

Sinh tự động bởi `scripts/make_tables.py` từ `results/E6/last/head_similarity_psm/final_head_ablation.csv`.
Mean ± std giữa các seed (16 17 18 19 20 21 22 23 24 25); mỗi seed lấy trung bình trên mọi cửa sổ test. Cột Normal/Anomaly chỉ tính trên cửa sổ có nhãn tương ứng.
Chưa có số bài báo để đối chiếu (Bảng 5 chưa có trong `configs/paper_results.csv`).

| Cặp head | Toàn bộ | Normal | Anomaly |
|---|---|---|---|
| Head 1 – Head 2 | 0.003±0.112 | 0.002±0.111 | 0.005±0.118 |
| Head 1 – Head 3 | 0.010±0.152 | 0.011±0.158 | 0.008±0.143 |
| Head 2 – Head 3 | 0.037±0.085 | 0.037±0.086 | 0.038±0.085 |
