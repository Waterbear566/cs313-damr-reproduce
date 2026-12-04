# Bảng 3 tái hiện – Ablation MSASB, AUROC (%), selection = `last`

Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu.
Nguồn: `results/E2/E2_summary.csv` (dòng DAMR) và `results/E4/E4_summary.csv`. Mean ± std trên seed 16 17 18. In đậm: cao nhất; gạch chân: cao thứ hai.

## Kết quả của nhóm

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | <u>64.9±3.8</u> | 67.6±0.9 | **77.9±2.1** |
| w/o MSASB | – | – | 64.2±3.6 | **68.5±0.4** | **77.9±2.1** |
| w/o MSASB(G) | – | – | **65.1±4.9** | <u>68.1±1.4</u> | **77.9±2.1** |
| w/o MSASB(L) | – | – | 64.4±4.1 | 67.7±0.6 | **77.9±2.1** |

## Kết quả của nhóm (số bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| DAMR | – | – | <u>64.9±3.8</u> (78.6) | 67.6±0.9 (72.5) | **77.9±2.1** (79.3) |
| w/o MSASB | – | – | 64.2±3.6 (78.4) | **68.5±0.4** (71.6) | **77.9±2.1** (79.1) |
| w/o MSASB(G) | – | – | **65.1±4.9** (77.9) | <u>68.1±1.4</u> (70.4) | **77.9±2.1** (79.2) |
| w/o MSASB(L) | – | – | 64.4±4.1 (78.5) | 67.7±0.6 (71.1) | **77.9±2.1** (79.2) |

## Δ so với DAMR đầy đủ (Δ bài báo trong ngoặc)

| Variant | SWaT | WADI | PSM | MSL | SMD |
|---|---|---|---|---|---|
| w/o MSASB | – | – | -0.6 (-0.2) | +0.9 (-0.9) | +0.0 (-0.2) |
| w/o MSASB(G) | – | – | +0.2 (-0.7) | +0.5 (-2.1) | +0.0 (-0.1) |
| w/o MSASB(L) | – | – | -0.5 (-0.1) | +0.1 (-1.4) | +0.0 (-0.1) |
