# Tiến độ và công việc – phần code (Nhóm 5)

Cập nhật: 04/12/2026 (xong E1–E6, dọn mục lỗi thời). File này dành cho những người làm code trong repo. Ai xong việc hoặc đổi trạng thái thì sửa file này trong PR của mình.

Ký hiệu: ✅ xong · 🟡 đang làm · ⬜ chưa bắt đầu · ⏸ đang chờ việc khác

---

## Tóm tắt

- **Đã xong:** dựng repo, README, quy ước kết quả, code ghi log cho E2, script chạy E2, notebook Kaggle, script kiểm tra dữ liệu, danh sách 11 điểm khác biệt giữa code và bài báo, E1 (thống kê dataset), E2 (DAMR gốc, seed 16–25), E3a (45 lượt baseline nhóm A, đã tính F1/flagged rate P99), E4 (ablation, seed 16–18), E5 (nhiễu Gaussian trên PSM), E6 (t-SNE MSL, độ tương đồng giữa các head PSM). Tổng hợp số liệu: [`tong_hop_E1_E6.md`](tong_hop_E1_E6.md).
- **E3b:** xong 36 lượt (4 baseline nhóm B × PSM/MSL/SMD × seed 16–18), đã gộp với E3a vào `results/E3/E3_summary.csv`.
- **E5:** đã chạy trên Kaggle (03/12/2026), kết quả và nhận xét ở [`E5_ket_qua.md`](E5_ket_qua.md).
- **E6:** đã merge (PR #16, 04/12/2026). Kết quả chính `results/E6/last/` (`model_last.pt`), bảng phụ `results/E6/best_test/`, nhận xét ở [`E6_README.md`](E6_README.md).
- **Chưa có:** script vẽ hình/bảng.
- **Việc gấp nhất:** script vẽ hình/bảng.
- **Drive chung:** đã đủ checkpoint/output E2–E6 trong `checkpoints/E2/` … `checkpoints/E6/`.

---

## Trạng thái theo thí nghiệm

| Mã | Thí nghiệm | Người làm | Số lần train | Trạng thái | Ghi chú |
|---|---|---|---|---|---|
| E1 | Thống kê dataset (Bảng 1) | Hoàng Khang | 0 | ✅ | `results/E1/E1_dataset_stats.csv`, `results/E1/E1_missing_values_by_feature.csv` |
| E2 | DAMR gốc, 3 dataset × 10 seed (16–25) | Mạnh Hùng, Huy Khang | 30 | ✅ | `results/E2/E2_DAMR.csv` (16–25), bảng chính `E2_summary.csv` (16–18), `E2_summary_10seeds.csv`; seed 0, 1, 2 là thí nghiệm phụ. Checkpoint: Drive chung `checkpoints/E2/` (`e2_outputs_seeds16-25.zip`) |
| E3a | DeepSVDD, ALOCC, USAD, GANF, MTGFlow | Hoàng Khang | 45 | ✅ | Epoch cuối; F1/flagged rate P99. DeepSVDD chính: `upstream_eval_bn`. Xem `docs/E3a_NHK_README.md`. Checkpoint: Drive chung `checkpoints/E3/E3a_checkpoints_45_runs.zip` |
| E3b | Anomaly Transformer, DCdetector, TFMAE, MtsCID | Minh Hoàng | 36 | ✅ | `results/E3/E3_{AnomalyTransformer,DCdetector,TFMAE,MtsCID}.csv`, bảng gộp E3a + E3b `results/E3/E3_summary.csv`. Epoch cuối; F1/flagged rate P99. Cách chạy và kiểm tra: [`E3b_huong_dan_ket_qua.md`](E3b_huong_dan_ket_qua.md). Checkpoint/scores: Drive chung `checkpoints/E3/E3b_checkpoints_36_runs.zip` (kèm `manifest_E3b.csv`, SHA256 từng checkpoint; bản sao manifest ở `results/E3/audit/manifest_E3b.csv`). Code chạy: commit `2e9ac41` (runner trùng bản trên main) |
| E4 | Ablation (5 biến thể) | Mạnh Hùng, Huy Khang | 45 | ✅ | `results/E4/E4_DAMR_ablation.csv`, `E4_summary.csv` (seed 16–18); nhận xét ở [`E4_ket_qua.md`](E4_ket_qua.md). Checkpoint: Drive chung `checkpoints/E4/e4_outputs.zip` |
| E5 | Nhiễu Gaussian trên PSM (Hình 5): DAMR full / single-scale / w/o MSASB, MtsCID, MTGFlow, Anomaly Transformer; σ ∈ {0, 0.5, 1, 1.5, 2} | Huy Khang | 3 (DAMR single-scale) | ✅ | Kết quả: `results/E5/E5_noise.csv`, `E5_summary.csv` (epoch cuối), `E5_noise_best.csv`, `E5_summary_best.csv` (DAMR `best_test`), hình `figures/plots/E5_PSM_noise.png`; nhận xét ở [`E5_ket_qua.md`](E5_ket_qua.md). DAMR single-scale cũng ghi vào `E4_DAMR_ablation.csv`/`E4_summary.csv`. Output Kaggle: Drive chung `checkpoints/E5/e5_outputs.zip` (~123 MB). Input Kaggle: Drive chung `checkpoints/E5/e5_inputs_PSM.zip` (~317 MB, checkpoint PSM seed 16–18 của E2 full, E4 wo_MSASB, E3 AT/MtsCID/MTGFlow). Code MTGFlow (MIT, commit `f8cb9ea`) ở `baselines/MTGFlow/source/` vì lượt PSM trong zip E3a không kèm code. σ = 0 khớp E3 (AT, MtsCID, MTGFlow lệch 0.0000 ở cả 9 lượt); số bài báo đọc từ hình ở `configs/paper_fig5.csv` |
| E6 | t-SNE trên MSL, độ tương đồng giữa các head | Huy Khang | 0 | ✅ | PR #16. Kết quả chính `results/E6/last/` (`model_last.pt`, epoch 40), bảng phụ `results/E6/best_test/` (`model.pt`); nhận xét ở [`E6_README.md`](E6_README.md). t-SNE MSL: bản w/o α(τ) & MPs tách lớp tốt hơn bản full (ngược Hình 3); cosine giữa các head trên PSM gần 0. Output Kaggle (cả `last`): Drive chung `checkpoints/E6/e6_outputs.zip` |

Đã train 159 lượt (E2 30, E3a 45, E3b 36, E4 45, E5 3), chưa tính 9 lượt phụ E2 seed 0–2. E5, E6 chỉ chấm lại checkpoint.

---

## Việc của từng người

### Vũ Cao Mạnh Hùng – quản lý repo, E2, E4
- [x] Dựng repo, README, `.gitignore`, `requirements.txt`
- [x] Thêm cờ ghi log (`--log_extra`, `--save_dir`, `--variant`, `--results_csv`), `common/results.py`, `scripts/run_e2.sh`
- [x] Notebook `notebooks/stage1_kaggle_smoke.ipynb`
- [x] Merge `e2-damr-logging` và `docs-doi-vai-tro` vào `main`
- [x] Chạy E2 trên PSM, MSL, SMD với seed 0, 1, 2 (thí nghiệm phụ về độ nhạy theo seed)
- [x] Chạy lại E2 với seed 16–25 (seed chung 16, 17, 18; đủ 10 lần như bài báo)
- [x] Chạy E4 trên Kaggle (PSM, MSL, SMD; 5 biến thể × seed 16–18)
- [x] Thêm cờ cho MSASB(G), MSASB(L), τ = 0.25 cố định, rồi chạy E4
- [x] Review PR của Hoàng Khang (E3a)
- [x] Review lại và merge PR #16 (E6)
- [x] Đưa `e4_outputs.zip` lên Drive chung `checkpoints/E4/`

### Ngô Hoàng Khang – E1, E3a, hàm metric chung, demo
- [x] Thống kê dataset E1 (Bảng 1): đã có trong `results/E1/E1_dataset_stats.csv` và `results/E1/E1_missing_values_by_feature.csv`
- [x] Hàm metric chung (`common/metrics.py`) và dữ liệu chung cho baseline (`common/data.py`): đã có, cần review
- [x] Chạy 5 baseline nhóm A (DeepSVDD, ALOCC, USAD, GANF, MTGFlow) × 3 dataset × 3 seed (16/17/18): đã có trong `results/E3/E3_*.csv`
- [x] Đưa code Colab của 5 baseline vào `baselines/<tên>/colab_E3a/` và notebook vào `notebooks/`
- [ ] Chuẩn bị demo
- [ ] Review PR của Mạnh Hùng và người làm E3b

### Lê Minh Hoàng – E3b
- [x] Đưa 4 baseline nhóm B vào `baselines/<tên>/` theo `baselines/README.md` và mẫu `baselines/_template/` (PR #13)
- [x] Ghi nguồn, commit repo gốc và chỗ khác bản gốc vào `baselines/<tên>/README.md`
- [x] Chạy đủ 36 lượt, tổng hợp `results/E3/E3_summary.csv`
- [x] Đưa checkpoint/scores E3b lên Drive chung `checkpoints/E3/E3b_checkpoints_36_runs.zip`

### Võ Huy Khang – chạy cùng E2/E4, E5, E6, đối chiếu số liệu
- [x] ~~Chạy cùng E2 và E4 để chia tải GPU~~ (không còn cần: E2, E4 đã xong)
- [x] Viết script E5: thêm nhiễu Gaussian vào test PSM, chấm bằng checkpoint có sẵn (DAMR + 3 baseline của Hình 5)
- [x] Chạy notebook E5 trên Kaggle
- [x] Đưa `e5_outputs.zip`, `e5_inputs_PSM.zip` lên Drive chung `checkpoints/E5/`, `e6_outputs.zip` lên `checkpoints/E6/`
- [x] Viết script E6: t-SNE trên MSL, độ tương đồng giữa các head trên PSM (PR #16)
- [x] Sửa PR #16 theo review (import, `model_last.pt`, `--resume`, đường dẫn tương đối, thư mục `results/E6/`)
- [x] Chạy lại notebook E6 trên Kaggle với `model_last.pt`, đưa kết quả vào `results/E6/last/`
- [x] Merge PR #16
- [ ] Đối chiếu số của nhóm với số bài báo; chỗ lệch quá độ lệch chuẩn thì ghi nguyên nhân vào `docs/`

### Nguyễn Trung Hiếu – script vẽ hình và bảng
- [ ] Viết script vẽ hình/bảng (PDF hoặc SVG) vào `figures/`, đọc từ các file `results/<E>/<E>_summary.csv` (danh sách ở `results/README.md`)
- [ ] Bảng đặt số của nhóm cạnh số bài báo, ghi mean ± std trên 3 seed
- [ ] Có thể làm trước bằng CSV giả theo đúng các cột quy ước

---

## Phát hiện cần nắm khi code

Chi tiết ở [`code_vs_paper.md`](code_vs_paper.md). Những điểm ảnh hưởng tới cách chạy và cách đọc kết quả:

1. Code chọn checkpoint theo **AUROC trên tập test**. Vì vậy nhóm báo cáo cả epoch code gốc chọn và epoch cuối.
2. Tham số của adaptive temperature **không được đưa vào optimizer**, nên τ không thật sự được học. Khi viết phần E4, không được nói "τ học được so với τ cố định".
3. Chấm lại cùng một checkpoint sẽ ra điểm hơi khác (lệch tới khoảng ±2.5 điểm AUROC trên PSM): bước kNN lấy ngẫu nhiên 10% đặc trưng, và MSASB lấy median theo các mẫu cùng batch (`code_vs_paper.md` mục 2, 18). E5 dùng một ngân hàng kNN cố định cho mọi σ nên so sánh giữa các σ không bị ảnh hưởng.
4. Hàm `permutation` thay mọi sensor bằng sensor 0 (bài báo không nói vậy, nhóm không sửa). MSASB làm FFT theo trục sensor, khớp bài báo ("along the spatial dimension"). Ngưỡng của MSASB gán theo nhóm mẫu chứ không theo head (mục 18), nên so sánh 6 scale với 1 scale ở E5 không chỉ đo số scale.

---

## Thứ tự làm và phụ thuộc

```
Dữ liệu PSM/MSL/SMD ──► E1
        │
        ├──► Notebook Kaggle (ước lượng thời gian) ──► E2 ──► E5, E6
        │                                          └──► E4 ──► E5
        └──► Hàm metric chung ──► E3a, E3b ──► E5
                                              
results/*.csv ──► Script vẽ hình/bảng ──► (giao cho nhóm báo cáo)
```

---

## Việc chung còn treo

- [x] Điền cột "Bài báo nói gì" trong `code_vs_paper.md` (đã đối chiếu PDF ngày 26/11/2026, PR #8)
- [ ] Xin quyền dữ liệu SWaT, WADI từ iTrust (làm nếu được cấp kịp)
- [x] Điền phiên bản CUDA và GPU vào README
- [x] Tạo thư mục Google Drive chung để lưu checkpoint, điền link vào README ([CS313_Nhom5](https://drive.google.com/drive/folders/1GFjHkxzl4lbacWTnEqqMfHJ2ybcXh9TP?usp=sharing))
- [ ] Chốt deadline cho từng giai đoạn: `<điền>`
