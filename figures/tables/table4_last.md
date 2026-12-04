# Bảng 4 tái hiện – Ablation adaptive temperature và multi-head, AUROC (%), selection = `last`

Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu.
Nguồn: `results/E2/E2_summary.csv` (dòng DAMR) và `results/E4/E4_summary.csv`. Mean ± std trên seed 16 17 18. In đậm: cao nhất; gạch chân: cao thứ hai.

## Kết quả của nhóm

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | **64.9±3.8** | **67.6±0.9** | <u>77.9±2.1</u> |
| w/o α(τ) (τ = 0.25) | – | – | <u>63.9±3.2</u> | <u>66.2±1.7</u> | 77.7±2.6 |
| w/o α(τ) & MPs | – | – | 61.5±4.1 | 65.9±1.7 | **78.0±2.4** |

## Kết quả của nhóm (số bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | **64.9±3.8** (78.6) | **67.6±0.9** (72.5) | <u>77.9±2.1</u> (79.3) |
| w/o α(τ) (τ = 0.25) | – | – | <u>63.9±3.2</u> (77.3) | <u>66.2±1.7</u> (67.9) | 77.7±2.6 (79.1) |
| w/o α(τ) & MPs | – | – | 61.5±4.1 (77.6) | 65.9±1.7 (67.6) | **78.0±2.4** (79.1) |

## Δ so với DAMR đầy đủ (Δ bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| w/o α(τ) (τ = 0.25) | – | – | -1.0 (-1.3) | -1.4 (-4.6) | -0.2 (-0.2) |
| w/o α(τ) & MPs | – | – | -3.3 (-1.0) | -1.7 (-4.9) | +0.1 (-0.2) |
