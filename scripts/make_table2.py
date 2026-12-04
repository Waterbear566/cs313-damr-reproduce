"""Dựng bảng so sánh kiểu Bảng 2 bài báo (AUROC %, mean ± std trên seed) từ kết quả của nhóm.

Đọc results/E2/E2_summary.csv (DAMR) và results/E3/E3_summary.csv (9 baseline), lấy đúng biến thể
dùng cho bảng chính, in đậm số cao nhất và gạch chân số cao thứ hai mỗi cột (giống bài báo).

Cách dùng (từ gốc repo):
    python scripts/make_table2.py                     # sinh cả 'last' (chính) và 'best_test' (phụ)
    python scripts/make_table2.py --selection last    # chỉ một loại

Output (thư mục figures/):
    table2_<selection>.md    bảng Markdown, kèm bảng thứ hai có số bài báo trong ngoặc
    table2_<selection>.tex   bảng LaTeX (booktabs), \\textbf / \\underline
"""
import argparse
import csv
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Biến thể dùng cho bảng chính (xem docs/E3a_NHK_README.md, docs/E3b_huong_dan_ket_qua.md)
VARIANT = {
    "DeepSVDD": "upstream_eval_bn",
    "ALOCC": "mtgflow_cnn_width16_safe_probe",
    "USAD": "shared_standard_sigmoid",
    "GANF": "official_water_augLag_shared_standard",
    "AnomalyTransformer": "full",
    "DCdetector": "official_source_adapted",
    "MTGFlow": "base",
    "TFMAE": "official_source_adapted",
    "MtsCID": "official_source_adapted",
    "DAMR": "full",
}
# Thứ tự dòng, tên hiển thị và venue như Bảng 2 bài báo
ROWS = [
    ("DeepSVDD", "DeepSVDD", "ICML'18"),
    ("ALOCC", "ALOCC", "TNNLS'20"),
    ("USAD", "USAD", "KDD'20"),
    ("GANF", "GANF", "ICLR'22"),
    ("AnomalyTransformer", "Anomaly Transformer", "ICLR'22"),
    ("DCdetector", "DCdetector", "KDD'23"),
    ("MTGFlow", "MTGFlow", "AAAI'23"),
    ("TFMAE", "TFMAE", "ICDE'24"),
    ("MtsCID", "MtsCID", "WWW'25"),
    ("DAMR", "DAMR (Ours)", "–"),
]
DATASETS = ["SWaT", "WADI", "PSM", "MSL", "SMD"]
SUMMARIES = ["E2_summary.csv", "E3_summary.csv"]


def load_ours(selection):
    vals = {}
    for name in SUMMARIES:
        with open(os.path.join(ROOT, "results", name[:2], name), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r["selection"] == selection and r["noise"] == "0"
                        and VARIANT.get(r["model"]) == r["variant"]):
                    key = (r["model"], r["dataset"])
                    if key in vals:
                        raise SystemExit(f"Trùng dòng cho {key} trong {name}")
                    vals[key] = (float(r["auroc_mean"]), float(r["auroc_std"]), r["seeds"])
    return vals


def load_paper():
    vals = {}
    with open(os.path.join(ROOT, "configs", "paper_results.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == "Bảng 2" and r["metric"] == "auroc" and r["variant"] == "full":
                vals[(r["model"], r["dataset"])] = (float(r["value"]), float(r["std"] or "nan"))
    return vals


def top2(vals):
    """{dataset: (cao nhất, cao thứ hai)} theo mean đã làm tròn 1 chữ số (giống số in ra)."""
    out = {}
    for d in DATASETS:
        s = sorted({round(vals[(m, d)][0], 1) for m, _, _ in ROWS if (m, d) in vals}, reverse=True)
        out[d] = (s + [None, None])[:2]
    return out


MD = {"pm": "±", "best": "**{}**", "second": "<u>{}</u>"}
TEX = {"pm": "$\\pm$", "best": "\\textbf{{{}}}", "second": "\\underline{{{}}}"}


def cell(vals, ranks, m, d, fmt, paper=None):
    if (m, d) not in vals:
        return "–"
    mu, sd = vals[(m, d)][:2]
    s = f"{mu:.1f}{fmt['pm']}{sd:.1f}"
    r = round(mu, 1)
    if r == ranks[d][0]:
        s = fmt["best"].format(s)
    elif r == ranks[d][1]:
        s = fmt["second"].format(s)
    if paper is not None and (m, d) in paper:
        s += f" ({paper[(m, d)][0]:.1f})"
    return s


def markdown(vals, paper, selection):
    ranks = top2(vals)
    seeds = sorted({v[2] for v in vals.values()})
    head = f"| Method | Venue | {' | '.join(DATASETS)} |\n|---|---|" + "---|" * len(DATASETS) + "\n"
    lines = [
        f"# Bảng 2 tái hiện – AUROC (%), selection = `{selection}`",
        "",
        "Sinh tự động bởi `scripts/make_table2.py` từ `results/E2/E2_summary.csv` và `results/E3/E3_summary.csv`.",
        f"Mean ± std (ddof = 1) trên seed {', '.join(seeds)}. In đậm: cao nhất; gạch chân: cao thứ hai.",
        "SWaT, WADI: nhóm không có dữ liệu.",
        "",
        "## Kết quả của nhóm",
        "",
        head.rstrip("\n"),
    ]
    for m, name, venue in ROWS:
        lines.append(f"| {name} | {venue} | " + " | ".join(cell(vals, ranks, m, d, MD) for d in DATASETS) + " |")
    lines += ["", "## Kết quả của nhóm (số bài báo trong ngoặc)", "", head.rstrip("\n")]
    for m, name, venue in ROWS:
        lines.append(f"| {name} | {venue} | "
                     + " | ".join(cell(vals, ranks, m, d, MD, paper) for d in DATASETS) + " |")
    return "\n".join(lines) + "\n"


def latex(vals, selection):
    ranks = top2(vals)
    sel_tex = selection.replace("_", "\\_")
    out = [
        "% Sinh tự động bởi scripts/make_table2.py – cần \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{AUROC (\\%) tái hiện trên 3 dataset, mean $\\pm$ std trên 3 seed (checkpoint: {selection.replace('_', '\\_')}). "
        "In đậm: cao nhất; gạch chân: cao thứ hai.}",
        "\\begin{tabular}{ll" + "c" * len(DATASETS) + "}",
        "\\toprule",
        "Method & Venue & " + " & ".join(DATASETS) + " \\\\",
        "\\midrule",
    ]
    for m, name, venue in ROWS:
        if m == "DAMR":
            out.append("\\midrule")
        cells = [cell(vals, ranks, m, d, TEX) for d in DATASETS]
        out.append(f"{name} & {venue} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\label{{tab:table2_{selection}}}", "\\end{table}"]
    return "\n".join(out).replace("–", "--") + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", choices=["last", "best_test"], nargs="+", default=["last", "best_test"])
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "figures", "tables"))
    args = ap.parse_args()

    paper = load_paper()
    os.makedirs(args.out_dir, exist_ok=True)
    for sel in args.selection:
        vals = load_ours(sel)
        missing = [(m, d) for m, _, _ in ROWS for d in ("PSM", "MSL", "SMD") if (m, d) not in vals]
        if missing:
            raise SystemExit(f"Thiếu kết quả ({sel}): {missing}")
        md, tex = markdown(vals, paper, sel), latex(vals, sel)
        for ext, text in (("md", md), ("tex", tex)):
            path = os.path.join(args.out_dir, f"table2_{sel}.{ext}")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            print("Đã ghi", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
