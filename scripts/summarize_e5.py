"""Bảng E5: AUROC (và AUPRC, F1) mean ± std trên seed theo từng mức nhiễu, đặt cạnh số đọc từ Hình 5 bài báo.

Cách dùng (từ gốc repo):
    python scripts/summarize_e5.py                                   # results/E5/E5_noise.csv -> results/E5/E5_summary.csv
    python scripts/summarize_e5.py results/E5/E5_noise_best.csv --out results/E5/E5_summary_best.csv

Mỗi (model, variant, dataset, noise, seed) trong CSV E5 chỉ có MỘT dòng (một checkpoint), nên không chọn epoch;
cột `epochs` ghi epoch của checkpoint. Thêm cột `drop_auroc` = AUROC(sigma) − AUROC(0) để đọc độ bền.
Số bài báo: configs/paper_fig5.csv (đọc bằng mắt từ hình, sai số khoảng 0.5 điểm).
"""
import argparse
import csv
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows (cp1252) không in được tiếng Việt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import ROOT, pick_epochs, read_rows, summarize  # noqa: E402

COLS = ["model", "variant", "dataset", "noise", "n_seeds", "seeds", "epochs", "auroc_mean", "auroc_std",
        "drop_auroc", "auprc_mean", "auprc_std", "f1_mean", "f1_std", "flagged_rate_mean", "flagged_rate_std",
        "paper_auroc", "diff_auroc", "paper_drop_auroc"]


def read_fig5(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["model"], r["variant"], r["dataset"], float(r["noise"]))] = float(r["auroc"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", default=[os.path.join(ROOT, "results", "E5", "E5_noise.csv")])
    ap.add_argument("--paper", default=os.path.join(ROOT, "configs", "paper_fig5.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "E5", "E5_summary.csv"))
    args = ap.parse_args()

    rows = read_rows(args.csv)
    # Mỗi (model, variant, dataset, seed, noise) chỉ được có MỘT dòng. Nhiều dòng nghĩa là chạy lại mà không bỏ
    # dòng cũ, hoặc gộp E5_noise.csv với E5_noise_best.csv; pick_epochs khi đó sẽ lặng lẽ lấy epoch lớn nhất.
    seen = Counter((r["model"], r["variant"], r["dataset"], r["seed"], float(r["noise"])) for r in rows)
    dup = [k for k, n in seen.items() if n > 1]
    if dup:
        raise SystemExit(f"{len(dup)} khóa có nhiều dòng, vd. {dup[:3]}. Bỏ dòng cũ bằng scripts/clear_results.py "
                         "và không gộp file last với best.")
    picked, warnings = pick_epochs(rows)
    for w in warnings:
        print("CẢNH BÁO:", w)
    table = [r for r in summarize(picked, {}) if r["selection"] == "last"]
    fig5 = read_fig5(args.paper)

    def paper(r, noise):
        # DAMR so theo biến thể; baseline ghi tên biến thể cài đặt, bài báo chỉ có một đường cho mỗi model.
        v = r["variant"] if r["model"] == "DAMR" else "full"
        return fig5.get((r["model"], v, r["dataset"], noise))

    clean = {(r["model"], r["variant"], r["dataset"]): r["auroc_mean"] for r in table if float(r["noise"]) == 0}
    for r in table:
        n = float(r["noise"])
        base = clean.get((r["model"], r["variant"], r["dataset"]))
        r["drop_auroc"] = "" if base in (None, "") else round(r["auroc_mean"] - base, 2)
        p, p0 = paper(r, n), paper(r, 0.0)
        r["paper_auroc"] = "" if p is None else p
        r["diff_auroc"] = "" if p is None else round(r["auroc_mean"] - p, 2)
        r["paper_drop_auroc"] = "" if p is None or p0 is None else round(p - p0, 2)
        if r["n_seeds"] < 3:
            print(f"CẢNH BÁO: {r['model']}/{r['variant']}/{r['dataset']}/noise {r['noise']} mới có {r['n_seeds']} seed")
    table.sort(key=lambda r: (r["dataset"], r["model"] != "DAMR", r["model"], r["variant"], float(r["noise"])))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)

    print("| model | variant | dataset | σ | AUROC | Δ so với σ=0 | bài báo | Δ bài báo |")
    print("|---|---|---|---|---|---|---|---|")
    for r in table:
        a = f"{r['auroc_mean']:.2f}" + (f" ± {r['auroc_std']:.2f}" if r["auroc_std"] != "" else "")
        print(f"| {r['model']} | {r['variant']} | {r['dataset']} | {r['noise']} | {a} | {r['drop_auroc']} | "
              f"{r['paper_auroc'] or '—'} | {r['paper_drop_auroc'] if r['paper_drop_auroc'] != '' else '—'} |")
    print(f"\nĐã ghi {args.out}")


if __name__ == "__main__":
    main()
