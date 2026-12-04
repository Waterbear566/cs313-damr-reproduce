# Bảng 8 tái hiện – Ngưỡng tần số θ đã học

Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu.
Nguồn: `results/E2/E2_theta.csv` (trích từ checkpoint E2 bằng `scripts/extract_theta.py`), số bài báo: `configs/paper_table8.csv`.
θ (`threshold_param` của MSASB) khởi tạo bằng 1,0, mỗi scale phổ một giá trị. θ của một checkpoint là trung bình 6 scale, rồi lấy mean ± std giữa các seed.

| Datasets | MSL | PSM | SMD | SWaT | WADI |
|---|---|---|---|---|---|
| θ nhóm, `last` | 0.856±0.003 | 0.934±0.001 | 0.996±0.000 | – | – |
| θ nhóm, `best_test` | 0.936±0.011 | 0.997±0.002 | 0.999±0.002 | – | – |
| θ bài báo | 0.83 | 0.93 | 0.77 | 0.46 | 0.83 |
| Seed | 16, 17, 18 | 16, 17, 18 | 16, 17, 18 | – | – |

| Datasets | MSL | PSM | SMD | SWaT | WADI |
|---|---|---|---|---|---|
| Min – max giữa 6 scale, `last` | 0.848 – 0.862 | 0.932 – 0.935 | 0.996 – 0.996 | – | – |


