# Bảng 4 tái hiện – Ablation adaptive temperature và multi-head, AUROC (%), selection = `best_test`

Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu.
Nguồn: `results/E2/E2_summary.csv` (dòng DAMR) và `results/E4/E4_summary.csv`. Mean ± std trên seed 16 17 18. In đậm: cao nhất; gạch chân: cao thứ hai.

## Kết quả của nhóm

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | 74.6±5.3 | **70.9±2.1** | 79.4±1.2 |
| w/o α(τ) (τ = 0.25) | – | – | **76.0±5.6** | 67.1±1.0 | <u>79.6±1.3</u> |
| w/o α(τ) & MPs | – | – | <u>75.9±3.5</u> | <u>67.8±0.9</u> | **79.7±1.3** |

## Kết quả của nhóm (số bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | 74.6±5.3 (78.6) | **70.9±2.1** (72.5) | 79.4±1.2 (79.3) |
| w/o α(τ) (τ = 0.25) | – | – | **76.0±5.6** (77.3) | 67.1±1.0 (67.9) | <u>79.6±1.3</u> (79.1) |
| w/o α(τ) & MPs | – | – | <u>75.9±3.5</u> (77.6) | <u>67.8±0.9</u> (67.6) | **79.7±1.3** (79.1) |

## Δ so với DAMR đầy đủ (Δ bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| w/o α(τ) (τ = 0.25) | – | – | +1.3 (-1.3) | -3.8 (-4.6) | +0.2 (-0.2) |
| w/o α(τ) & MPs | – | – | +1.3 (-1.0) | -3.2 (-4.9) | +0.2 (-0.2) |
