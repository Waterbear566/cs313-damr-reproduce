# E3b – Hướng dẫn chạy và lấy kết quả

Tài liệu cho người chạy E3b (Anomaly Transformer, DCdetector, TFMAE, MtsCID) và người tổng hợp bảng E3.
Mục tiêu: kết quả E3b có **cùng định dạng, cùng quy ước** với E2/E3a/E4, để `scripts/summarize.py` gộp được ngay
mà không phải sửa tay.

## 1. Cần nộp những gì

36 lượt = 4 model × PSM/MSL/SMD × seed 16/17/18. Mỗi lượt ghi **mỗi epoch một dòng** vào CSV.

| Đầu ra | Đường dẫn | Commit lên repo? |
|---|---|---|
| Kết quả từng epoch | `results/E3/E3_AnomalyTransformer.csv`, `results/E3/E3_DCdetector.csv`, `results/E3/E3_TFMAE.csv`, `results/E3/E3_MtsCID.csv` | **Có** |
| Bảng tổng hợp toàn bộ E3 (E3a + E3b) | `results/E3/E3_summary.csv` | **Có** |
| Điểm bất thường từng epoch | `checkpoints/E3/<Model>/<dataset>_seed_<k>/scores/` (`epoch_XXX.npy`, `val_epoch_XXX.npy`, `labels.npy`) | Không, đưa lên Drive |
| Checkpoint epoch cuối | `checkpoints/E3/<Model>/<dataset>_seed_<k>/model_last.pt` | Không, đưa lên Drive |
| Log | `logs/E3_<Model>_<dataset>_seed<k>.log` | Không (đã nằm trong `.gitignore`), đưa lên Drive |

Các runner tự ghi đúng chỗ thông qua `common.results.record_epoch`. **Không tự ghi CSV, không tự tính AUROC/F1.**

### Schema CSV (cố định, giống mọi thí nghiệm khác)

```
model,variant,dataset,seed,noise,epoch,auroc,auprc,f1,flagged_rate,runtime_s
```

- `auroc`, `auprc`: theo cửa sổ, không point adjustment; `auprc` là average precision.
- `f1`, `flagged_rate`: ngưỡng = **P99 điểm validation** của chính lượt đó (không nhìn tập test).
- Metric để ở dạng 0–1 (chưa nhân 100); `summarize.py` sẽ nhân 100.
- `runtime_s`: thời gian một epoch (train + chấm điểm val/test).

### Số dòng mong đợi

Epoch lấy theo preset từng dataset trong `run.py` (theo repo gốc). Nếu số dòng khác bảng dưới thì lượt đó
bị thiếu, bị chạy trùng hoặc bị ghi đè `--epochs`.

| Model | `variant` | Epoch PSM / MSL / SMD | Batch PSM / MSL / SMD | Số dòng (3 seed) |
|---|---|---|---|---|
| AnomalyTransformer | `full` (bản tự viết lại) | 3 / 3 / 10 | 256 / 256 / 256 | 3 × (3 + 3 + 10) = **48** |
| DCdetector | `official_source_adapted` | 3 / 3 / 2 | 256 / 64 / 256 | 3 × (3 + 3 + 2) = **24** |
| TFMAE | `official_source_adapted` | 1 / 1 / 1 | 64 / 64 / 64 | 3 × 3 = **9** |
| MtsCID | `official_source_adapted` | 20 / 20 / 20 | 64 / 64 / 64 | 3 × 3 × 20 = **180** |

Nếu nhóm đổi tên `variant` của AnomalyTransformer (ví dụ thành `self_reimplemented`), phải đổi **trước** khi chạy,
vì `summarize.py` gom nhóm theo `variant`.

## 2. Trước khi chạy

1. **Chạy bằng đúng code sẽ được merge.** Kết quả trong `results/` phải sinh từ đúng phiên bản `baselines/<Model>/run.py`
   nằm trên `main` sau khi merge. Nếu sửa runner sau khi đã chạy (đổi cách tính điểm, LR, preset…), phải chạy lại
   các lượt bị ảnh hưởng. Ghi lại commit đã dùng (notebook in ra bằng `git log --oneline -1`).
2. Dữ liệu ở `DAMR/data/psm`, `DAMR/data/msl`, `DAMR/data/smd`, kiểm tra bằng
   `python scripts/check_data.py --root DAMR/data --datasets PSM MSL SMD`.
3. Dùng GPU: cả 4 runner mặc định `--device cuda:0`. Nếu không có GPU, runner tự chuyển sang CPU, nhưng MtsCID 20 epoch chạy trên CPU sẽ rất lâu.

## 3. Chạy

### Chạy thử (bắt buộc, không lẫn vào kết quả thật)

```bash
for m in AnomalyTransformer DCdetector TFMAE MtsCID; do
  python baselines/$m/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --epochs 1 --exp smoke
done
```

`--exp smoke` ghi vào `results/smoke_<Model>.csv` và `checkpoints/smoke/`. Kiểm tra:
- chạy không lỗi;
- AUROC khác 0,5 rõ rệt;
- điểm không phải hằng số (xem mục 4, kiểm tra `np.std(score) > 0`).

**Không commit `results/smoke_*.csv`.** Xóa đi sau khi kiểm tra xong.

### Chạy thật

```bash
bash scripts/run_e3b.sh                                   # đủ 36 lượt
MODELS="MtsCID" SEEDS="16 17" bash scripts/run_e3b.sh SMD # chỉ chạy một phần
```

Hoặc dùng `notebooks/e3b_kaggle_run.ipynb` (Kaggle, GPU T4). Phiên Kaggle tối đa 12 giờ: chia theo `MODELS`/`DATASETS`,
ví dụ phiên 1 chạy AnomalyTransformer + DCdetector + TFMAE, phiên 2 chạy MtsCID.

- **Không truyền `--epochs`/`--batch_size`** khi chạy thật, để runner lấy preset.
- Giữ `--exp E3` (mặc định). Kết quả E3b phải nằm cạnh E3a trong `results/E3/E3_*.csv` và `checkpoints/E3/`.
- Nếu một lượt đã có trong CSV, runner sẽ báo trùng và dừng lượt đó. Đây là chủ ý, để tránh ghi đè.

### Gộp kết quả từ nhiều phiên

Mỗi phiên Kaggle sinh ra một bộ `results/E3/E3_<Model>.csv` riêng. Khi gộp:
- nối các dòng của cùng model vào **một** file `results/E3/E3_<Model>.csv`, chỉ giữ **một** dòng header;
- không để một lượt (model, dataset, seed) xuất hiện ở hai phiên. Nếu có, chỉ giữ một bản đầy đủ;
- **không động vào** `results/E3/E3_{ALOCC,DeepSVDD,GANF,MTGFlow,USAD}.csv` (kết quả E3a).

### Chạy lại một lượt

Xóa **cả** các dòng của lượt đó trong `results/E3/E3_<Model>.csv` **và** thư mục `checkpoints/E3/<Model>/<dataset>_seed_<k>/`,
rồi chạy lại. Nếu chỉ xóa CSV, file `scores/` cũ có thể lẫn với file mới. Nếu chỉ xóa checkpoint, runner báo trùng.

## 4. Kiểm tra trước khi nộp

Chạy từ gốc repo. Đoạn này kiểm tra số dòng, epoch, trùng lặp, giá trị metric, và (nếu có thư mục `checkpoints/`)
tính lại AUROC từ file điểm để đối chiếu với CSV.

```python
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EPOCHS = {"AnomalyTransformer": {"PSM": 3, "MSL": 3, "SMD": 10},
          "DCdetector":         {"PSM": 3, "MSL": 3, "SMD": 2},
          "TFMAE":              {"PSM": 1, "MSL": 1, "SMD": 1},
          "MtsCID":             {"PSM": 20, "MSL": 20, "SMD": 20}}
COLS = ["model", "variant", "dataset", "seed", "noise", "epoch",
        "auroc", "auprc", "f1", "flagged_rate", "runtime_s"]
ok = True
for model, ep in EPOCHS.items():
    path = f"results/E3/E3_{model}.csv"
    if not os.path.exists(path):
        print(f"[THIẾU] {path}"); ok = False; continue
    df = pd.read_csv(path)
    if list(df.columns) != COLS:
        print(f"[SCHEMA] {model}: {list(df.columns)}"); ok = False
    if df.duplicated(["dataset", "seed", "epoch"]).any():
        print(f"[TRÙNG] {model}: có (dataset, seed, epoch) lặp lại"); ok = False
    if df.variant.nunique() != 1:
        print(f"[VARIANT] {model}: {df.variant.unique()}"); ok = False
    for ds, n_ep in ep.items():
        for seed in (16, 17, 18):
            run = df[(df.dataset == ds) & (df.seed == seed)].sort_values("epoch")
            if list(run.epoch) != list(range(1, n_ep + 1)):
                print(f"[EPOCH] {model}/{ds}/seed{seed}: {list(run.epoch)} (cần 1..{n_ep})"); ok = False
                continue
            last = run.iloc[-1]
            if last[["auroc", "auprc", "f1", "flagged_rate"]].isna().any():
                print(f"[NaN] {model}/{ds}/seed{seed}"); ok = False
            if abs(last.auroc - 0.5) < 0.005:
                print(f"[CẢNH BÁO] {model}/{ds}/seed{seed}: AUROC {last.auroc:.4f} ≈ 0,5, điểm có thể là hằng số")
            sd = f"checkpoints/E3/{model}/{ds}_seed_{seed}/scores"
            f_score = f"{sd}/epoch_{n_ep:03d}.npy"
            if os.path.exists(f_score):
                s, y = np.load(f_score), np.load(f"{sd}/labels.npy")
                if np.std(s) == 0:
                    print(f"[HẰNG SỐ] {f_score}"); ok = False
                elif abs(roc_auc_score(y, s) - last.auroc) > 1e-5:
                    print(f"[LỆCH] {model}/{ds}/seed{seed}: CSV {last.auroc:.6f} vs npy {roc_auc_score(y, s):.6f}"); ok = False
                if not os.path.exists(f"{sd}/val_epoch_{n_ep:03d}.npy"):
                    print(f"[THIẾU VAL] {sd}"); ok = False
    print(f"{model}: {len(df)} dòng")
print("ĐẠT" if ok else "CHƯA ĐẠT, xem các dòng ở trên")
```

Kết quả phải in `ĐẠT`, với số dòng 48 / 24 / 9 / 180 như bảng ở mục 1.

## 5. Tổng hợp bảng E3

```bash
python scripts/summarize.py results/E3/E3_*.csv --seeds 16 17 18 --out results/E3/E3_summary.csv
```

- Mỗi (model, variant, dataset) có hai dòng: `best_test` và `last`. **Bảng chính dùng `selection = last`** cho mọi model
  (nhóm đã chốt). `best_test` chọn epoch bằng tập test, chỉ dùng để tham khảo.
- Với TFMAE (1 epoch), `best_test` và `last` trùng nhau. Đây là bình thường.
- DeepSVDD có hai variant: bảng chính lấy `upstream_eval_bn`, còn `mtgflow_repo_cnn_no_pretrain` chỉ để tham khảo.
- `summarize.py` phải **không** in `CẢNH BÁO: ... trùng epoch` hoặc `mới có N seed`. Nếu có, quay lại mục 3/4.
- Cột `paper_auroc`, `diff_auroc` lấy từ `configs/paper_results.csv`. Variant `official_source_adapted` không có
  trong bài báo, nên script tự so với dòng `full`.

Bảng AUROC gọn cho báo cáo:

```python
import pandas as pd
s = pd.read_csv("results/E3/E3_summary.csv")
s = s[(s.selection == "last") & ~((s.model == "DeepSVDD") & (s.variant != "upstream_eval_bn"))]
s["AUROC"] = s.auroc_mean.map("{:.2f}".format) + " ± " + s.auroc_std.map("{:.2f}".format)
print(s.pivot_table(index="model", columns="dataset", values="AUROC", aggfunc="first"))
```

## 6. Nộp

1. **Commit vào PR E3b:** 4 file `results/E3/E3_<Model>.csv` của E3b, `results/E3/E3_summary.csv` và `results/E3/audit/manifest_E3b.csv`. Không commit
   `results/smoke_*.csv`, `checkpoints/`, `*.pt`, log hay dữ liệu.
2. **Đưa lên Drive chung** `CS313_Nhom5/checkpoints/E3/`: file `E3b_checkpoints_36_runs.zip` do mục 5 của notebook tạo,
   gồm `checkpoints/E3/{AnomalyTransformer,DCdetector,TFMAE,MtsCID}/` (có `scores/` và **`model_last.pt`**, cần cho E5),
   `logs/E3_*.log` và `manifest_E3b.csv` (mỗi lượt một dòng, có SHA256 của checkpoint để kiểm tra sau khi tải).
   Giữ nguyên cấu trúc thư mục như trong repo để E5/E6 giải nén vào gốc repo là dùng được ngay. Làm theo `DOC_TRUOC.txt`.
   Nếu đã lỡ tải output thiếu `.pt`: mở lại bản Kaggle đã Save, tab **Output** vẫn giữ toàn bộ `/kaggle/working`.
3. **Cập nhật** hàng E3b trong `docs/tien_do.md`: trạng thái ✅, đường dẫn CSV, vị trí zip trên Drive, commit code đã chạy.
4. Ghi vào README từng model những chỗ khác repo gốc mà ảnh hưởng tới số liệu: window 60 (bản gốc 100),
   patch SMD của DCdetector là `[5]` (bản gốc `[5,7]`), cách gộp điểm theo window, có hay không có LR scheduler.

## 7. Lỗi hay gặp

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| `Run da ton tai ...` | Lượt đã có trong CSV. Xem mục "Chạy lại một lượt" |
| Số dòng ít hơn bảng mục 1 | Phiên Kaggle bị ngắt giữa chừng, hoặc đã truyền `--epochs` |
| Số dòng nhiều hơn, `summarize.py` báo trùng epoch | Gộp hai phiên chạy cùng một lượt, hoặc chạy lại mà không xóa dòng cũ |
| AUROC ≈ 0,5 mọi seed, F1 ≈ 0 | Điểm là hằng số (softmax rồi lấy trung bình trên cùng một trục), hoặc đảo dấu điểm |
| AUROC < 0,5 rõ rệt | Dấu điểm bị ngược (điểm cao phải nghĩa là bất thường) |
| Kết quả có cả `E3b_*.csv` lẫn `E3_*.csv` | Chạy với `--exp E3b`. Phải dùng `--exp E3` |
