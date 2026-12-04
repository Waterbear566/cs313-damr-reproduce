# Bảng 3 tái hiện – Ablation MSASB, AUROC (%), selection = `best_test`

Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu.
Nguồn: `results/E2/E2_summary.csv` (dòng DAMR) và `results/E4/E4_summary.csv`. Mean ± std trên seed 16 17 18. In đậm: cao nhất; gạch chân: cao thứ hai.

## Kết quả của nhóm

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | <u>74.6±5.3</u> | <u>70.9±2.1</u> | **79.4±1.2** |
| w/o MSASB | – | – | **74.8±5.3** | **71.0±1.9** | **79.4±1.2** |
| w/o MSASB(G) | – | – | <u>74.6±5.3</u> | 70.6±2.3 | **79.4±1.2** |
| w/o MSASB(L) | – | – | <u>74.6±5.3</u> | 70.2±2.5 | **79.4±1.2** |

## Kết quả của nhóm (số bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | <u>74.6±5.3</u> (78.6) | <u>70.9±2.1</u> (72.5) | **79.4±1.2** (79.3) |
| w/o MSASB | – | – | **74.8±5.3** (78.4) | **71.0±1.9** (71.6) | **79.4±1.2** (79.1) |
| w/o MSASB(G) | – | – | <u>74.6±5.3</u> (77.9) | 70.6±2.3 (70.4) | **79.4±1.2** (79.2) |
| w/o MSASB(L) | – | – | <u>74.6±5.3</u> (78.5) | 70.2±2.5 (71.1) | **79.4±1.2** (79.2) |

## Δ so với DAMR đầy đủ (Δ bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| w/o MSASB | – | – | +0.1 (-0.2) | +0.1 (-0.9) | +0.0 (-0.2) |
| w/o MSASB(G) | – | – | +0.0 (-0.7) | -0.3 (-2.1) | +0.0 (-0.1) |
| w/o MSASB(L) | – | – | +0.0 (-0.1) | -0.7 (-1.4) | +0.0 (-0.1) |
