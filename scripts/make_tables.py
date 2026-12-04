"""Dựng các bảng còn lại của bài báo (ngoài Bảng 2, xem make_table2.py) từ kết quả của nhóm.

    Bảng 1  thống kê dataset              <- results/E1/E1_dataset_stats.csv
    Bảng 3  ablation MSASB                <- results/E2/E2_summary.csv + results/E4/E4_summary.csv
    Bảng 4  ablation temperature / head   <- results/E2/E2_summary.csv + results/E4/E4_summary.csv
    Bảng 5  cosine giữa các head (PSM)    <- results/E6/<selection>/head_similarity_psm/
    Bảng 8  ngưỡng tần số θ đã học       <- results/E2/E2_theta.csv (chạy scripts/extract_theta.py trước)
    Hình 3  silhouette t-SNE (MSL, phụ)   <- results/E6/<selection>/tsne_msl/tsne_summary.csv

Cách dùng (từ gốc repo):
    python scripts/make_tables.py

Output trong figures/: table1.{md,tex}, table8.{md,tex}, table3_<sel>.{md,tex}, table4_<sel>.{md,tex},
table5_<sel>.{md,tex}, table_tsne_<sel>.{md,tex} với <sel> = last (chính), best_test (phụ).
AUROC theo %, mean ± std (ddof = 1) trên các seed; in đậm cao nhất, gạch chân cao thứ hai mỗi cột.
"""
import csv
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "figures", "tables")
SELECTIONS = ["last", "best_test"]
DATASETS = ["SWaT", "WADI", "PSM", "MSL", "SMD"]
HEADER = "Sinh tự động bởi `scripts/make_tables.py`. SWaT, WADI: nhóm không có dữ liệu."

# Tên dòng như bài báo
TABLE3 = [("full", "DAMR"), ("wo_MSASB", "w/o MSASB"),
          ("wo_MSASB_G", "w/o MSASB(G)"), ("wo_MSASB_L", "w/o MSASB(L)")]
TABLE4 = [("full", "DAMR"), ("fixed_tau_0.25", "w/o α(τ) (τ = 0.25)"),
          ("wo_temp_multihead", "w/o α(τ) & MPs")]

MD = {"pm": "±", "best": "**{}**", "second": "<u>{}</u>", "dash": "–"}
TEX = {"pm": "$\\pm$", "best": "\\textbf{{{}}}", "second": "\\underline{{{}}}", "dash": "--"}


def read_csv(*parts):
    with open(os.path.join(ROOT, *parts), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, md, tex):
    os.makedirs(OUT, exist_ok=True)
    for ext, text in (("md", md), ("tex", tex)):
        path = os.path.join(OUT, f"{name}.{ext}")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("Đã ghi", os.path.relpath(path, ROOT))


def tex_escape(s):
    return (s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
            .replace("α(τ)", "$\\alpha(\\tau)$")
            .replace("τ", "$\\tau$").replace("θ", "$\\theta$").replace("–", "--"))


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def tex_table(caption, label, header, rows, align, midrule_before=()):
    out = ["% Sinh tự động bởi scripts/make_tables.py – cần \\usepackage{booktabs}",
           "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}",
           f"\\begin{{tabular}}{{{align}}}", "\\toprule",
           " & ".join(tex_escape(h) for h in header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrule_before:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(out) + "\n"


def ranked_cells(vals, keys, cols, fmt, digits=1, paper=None):
    """vals[(key, col)] = (mean, std). Trả về {key: [ô...]} với in đậm/gạch chân theo cột."""
    ranks = {}
    for c in cols:
        s = sorted({round(vals[(k, c)][0], digits) for k in keys if (k, c) in vals}, reverse=True)
        ranks[c] = (s + [None, None])[:2]
    out = {}
    for k in keys:
        cells = []
        for c in cols:
            if (k, c) not in vals:
                cells.append(fmt["dash"])
                continue
            mu, sd = vals[(k, c)]
            s = f"{mu:.{digits}f}{fmt['pm']}{sd:.{digits}f}"
            if round(mu, digits) == ranks[c][0]:
                s = fmt["best"].format(s)
            elif round(mu, digits) == ranks[c][1]:
                s = fmt["second"].format(s)
            if paper is not None and (k, c) in paper:
                s += f" ({paper[(k, c)]:.{digits}f})"
            cells.append(s)
        out[k] = cells
    return out


# ---------------------------------------------------------------- Bảng 1
def table1():
    rows = {(r["dataset"], r["split"]): r for r in read_csv("results", "E1", "E1_dataset_stats.csv")}
    paper = {r["dataset"]: r for r in read_csv("configs", "paper_table1.csv")}
    header = ["Dataset", "#Dims", "#Train", "#Test", "Anomaly (%)"]
    body, cmp_rows = [], []
    for d in DATASETS:
        p = paper[d]
        p_cells = [p["n_features"], f"{int(p['n_train']):,}", f"{int(p['n_test']):,}",
                   f"{float(p['anomaly_rate_pct']):.1f}"]
        if (d, "test") not in rows:
            cmp_rows.append([d] + [f"– ({c})" for c in p_cells])
            continue
        tr, te = rows[(d, "train")], rows[(d, "test")]
        ours = [te["n_features"], f"{int(tr['n_points']):,}", f"{int(te['n_points']):,}",
                f"{float(te['anomaly_rate_pct']):.2f}"]
        body.append([d] + ours)
        cmp_rows.append([d] + [f"{o} ({c})" for o, c in zip(ours, p_cells)])
    md = "\n".join([
        "# Bảng 1 tái hiện – Thống kê dataset", "", HEADER,
        "Nguồn: `results/E1/E1_dataset_stats.csv`, số bài báo: `configs/paper_table1.csv`. "
        "Tỉ lệ bất thường tính trên tập test.", "",
        "## Số liệu của nhóm", "",
        md_table(header, body), "",
        "## Đối chiếu với bài báo (số bài báo trong ngoặc)", "",
        md_table(header, cmp_rows), ""])
    tex = tex_table("Thống kê dataset (tỉ lệ bất thường tính trên tập test).", "tab:table1",
                    header, [[c.replace(",", "{,}") for c in r] for r in body], "lrrrr")
    write("table1", md, tex)


# ---------------------------------------------------------------- Bảng 3, 4
def load_ablation(selection):
    vals, seeds = {}, set()
    for name in ("E2_summary.csv", "E4_summary.csv"):
        for r in read_csv("results", name[:2], name):
            if r["model"] == "DAMR" and r["selection"] == selection and r["noise"] == "0":
                key = (r["variant"], r["dataset"])
                if key in vals:
                    raise SystemExit(f"Trùng dòng cho {key} trong {name}")
                vals[key] = (float(r["auroc_mean"]), float(r["auroc_std"]))
                seeds.add(r["seeds"])
    return vals, seeds


def load_paper_ablation():
    paper = {}
    for r in read_csv("configs", "paper_results.csv"):
        if r["model"] != "DAMR" or r["metric"] != "auroc":
            continue
        if r["source"] in ("Bảng 3", "Bảng 4") or (r["source"] == "Bảng 2" and r["variant"] == "full"):
            paper[(r["variant"], r["dataset"])] = float(r["value"])
    return paper


def ablation_table(num, rows, title, selection):
    vals, seeds = load_ablation(selection)
    keys = [k for k, _ in rows]
    missing = [(k, d) for k in keys for d in ("PSM", "MSL", "SMD") if (k, d) not in vals]
    if missing:
        raise SystemExit(f"Thiếu kết quả Bảng {num} ({selection}): {missing}")
    paper = load_paper_ablation()
    header = ["Variant"] + DATASETS
    md_ours = ranked_cells(vals, keys, DATASETS, MD)
    md_pap = ranked_cells(vals, keys, DATASETS, MD, paper=paper)
    # Δ so với bản full (chỉ dataset nhóm có)
    delta_rows = []
    for k, name in rows[1:]:
        ds = []
        for d in DATASETS:
            if (k, d) in vals:
                ours = vals[(k, d)][0] - vals[("full", d)][0]
                pap = paper[(k, d)] - paper[("full", d)]
                ds.append(f"{ours:+.1f} ({pap:+.1f})")
            else:
                ds.append("–")
        delta_rows.append([name] + ds)
    md = "\n".join([
        f"# Bảng {num} tái hiện – {title}, AUROC (%), selection = `{selection}`", "", HEADER,
        f"Nguồn: `results/E2/E2_summary.csv` (dòng DAMR) và `results/E4/E4_summary.csv`. "
        f"Mean ± std trên seed {', '.join(sorted(seeds))}. In đậm: cao nhất; gạch chân: cao thứ hai.", "",
        "## Kết quả của nhóm", "",
        md_table(header, [[n] + md_ours[k] for k, n in rows]), "",
        "## Kết quả của nhóm (số bài báo trong ngoặc)", "",
        md_table(header, [[n] + md_pap[k] for k, n in rows]), "",
        "## Δ so với DAMR đầy đủ (Δ bài báo trong ngoặc)", "",
        md_table(header, delta_rows), ""])
    tex_cells = ranked_cells(vals, keys, DATASETS, TEX)
    sel_tex = selection.replace("_", "\\_")
    tex = tex_table(f"{title}: AUROC (\\%), mean $\\pm$ std trên 3 seed (checkpoint: {sel_tex}).",
                    f"tab:table{num}_{selection}", header,
                    [[tex_escape(n)] + tex_cells[k] for k, n in rows], "l" + "c" * len(DATASETS),
                    midrule_before=(1,))
    write(f"table{num}_{selection}", md, tex)


# ---------------------------------------------------------------- Bảng 5
PAIRS = ["Head_1-Head_2", "Head_1-Head_3", "Head_2-Head_3"]


def table5(selection):
    final = {r["head_pair"]: r for r in
             read_csv("results", "E6", selection, "head_similarity_psm", "final_head_ablation.csv")}
    cols = [("mean_cosine_similarity", "std_across_seeds", "Toàn bộ"),
            ("mean_cos_normal", "std_cos_normal", "Normal"),
            ("mean_cos_anomaly", "std_cos_anomaly", "Anomaly")]
    seeds = final[PAIRS[0]]["seeds"]

    def rows(pm):
        return [[p.replace("_", " ").replace("-", " – ")]
                + [f"{float(final[p][m]):.3f}{pm}{float(final[p][s]):.3f}" for m, s, _ in cols]
                for p in PAIRS]

    paper = {r["head_pair"]: float(r["similarity"]) for r in read_csv("configs", "paper_table5.csv")
             if r["dataset"] == "PSM"}
    header = ["Cặp head"] + [c for _, _, c in cols] + ["Bài báo (PSM)"]
    md_rows = [r + [f"{paper[p]:.2f}"] for r, p in zip(rows("±"), PAIRS)]
    tex_rows = [r + [f"{paper[p]:.2f}"] for r, p in zip(rows("$\\pm$"), PAIRS)]
    md = "\n".join([
        f"# Bảng 5 tái hiện – Cosine giữa embedding các head trên PSM, selection = `{selection}`", "",
        "Sinh tự động bởi `scripts/make_tables.py` từ "
        f"`results/E6/{selection}/head_similarity_psm/final_head_ablation.csv`.",
        f"Mean ± std giữa các seed ({seeds}); mỗi seed lấy trung bình trên mọi cửa sổ test. "
        "Cột Normal/Anomaly chỉ tính trên cửa sổ có nhãn tương ứng.",
        "Cột cuối: số bài báo (Bảng 5, `configs/paper_table5.csv`). Bài báo không nói cách tính "
        "(theo từng cửa sổ hay trên embedding trung bình), nên hai cột có thể không cùng định nghĩa; "
        "xem `docs/bang_ket_qua.md`.", "",
        md_table(header, md_rows), ""])
    sel_tex = selection.replace("_", "\\_")
    tex = tex_table(f"Cosine giữa embedding các head trên PSM, mean $\\pm$ std trên {len(seeds.split())} seed "
                    f"(checkpoint: {sel_tex}).", f"tab:table5_{selection}", header,
                    tex_rows, "lcccc")
    write(f"table5_{selection}", md, tex)


# ---------------------------------------------------------------- t-SNE (Hình 3)
TSNE_MODELS = [("DAMR_full_E2", "DAMR"), ("DAMR_wo_temp_multihead_E4", "w/o α(τ) & MPs")]


def table_tsne(selection):
    data = read_csv("results", "E6", selection, "tsne_msl", "tsne_summary.csv")
    vals, seeds = {}, set()
    for m, _ in TSNE_MODELS:
        for col in ("silhouette_embedding", "silhouette_tsne"):
            xs = [float(r[col]) for r in data if r["model"] == m]
            seeds |= {r["seed"] for r in data if r["model"] == m}
            vals[(m, col)] = (statistics.mean(xs), statistics.stdev(xs))
    cols = ["silhouette_embedding", "silhouette_tsne"]
    header = ["Mô hình", "Silhouette (embedding)", "Silhouette (t-SNE 2D)"]
    keys = [m for m, _ in TSNE_MODELS]
    md_c = ranked_cells(vals, keys, cols, MD, digits=3)
    tex_c = ranked_cells(vals, keys, cols, TEX, digits=3)
    md = "\n".join([
        f"# Silhouette t-SNE trên MSL (bổ sung cho Hình 3), selection = `{selection}`", "",
        "Sinh tự động bởi `scripts/make_tables.py` từ "
        f"`results/E6/{selection}/tsne_msl/tsne_summary.csv`.",
        f"Silhouette (cosine) giữa nhãn Normal/Anomaly, mean ± std trên seed {', '.join(sorted(seeds))}; "
        "càng cao càng tách lớp rõ. In đậm: cao nhất.", "",
        md_table(header, [[n] + md_c[m] for m, n in TSNE_MODELS]), ""])
    sel_tex = selection.replace("_", "\\_")
    tex = tex_table(f"Silhouette giữa Normal và Anomaly trên MSL, mean $\\pm$ std trên {len(seeds)} seed "
                    f"(checkpoint: {sel_tex}).", f"tab:tsne_{selection}", header,
                    [[tex_escape(n)] + tex_c[m] for m, n in TSNE_MODELS], "lcc")
    write(f"table_tsne_{selection}", md, tex)


# ---------------------------------------------------------------- Bảng 8
T8_DATASETS = ["MSL", "PSM", "SMD", "SWaT", "WADI"]  # thứ tự như Bảng 8 bài báo
MAIN_SEEDS, FALLBACK_SEEDS = ["16", "17", "18"], ["0", "1", "2"]


def table8():
    """θ của mỗi checkpoint = trung bình 6 scale; rồi mean ± std giữa các seed.
    Dùng seed 16–18 nếu đủ checkpoint, nếu không thì tạm dùng seed 0–2 (ghi rõ trong bảng)."""
    theta = {}
    for r in read_csv("results", "E2", "E2_theta.csv"):
        theta.setdefault((r["dataset"], r["selection"], r["seed"]), []).append(float(r["theta"]))
    paper = {r["dataset"]: float(r["theta"]) for r in read_csv("configs", "paper_table8.csv")}

    stats, used, ranges = {}, {}, {}
    for d in T8_DATASETS:
        for seeds in (MAIN_SEEDS, FALLBACK_SEEDS):
            if all((d, "last", s) in theta for s in seeds):
                used[d] = seeds
                break
        if d not in used:
            continue
        for sel in SELECTIONS:
            per_seed = [statistics.mean(theta[(d, sel, s)]) for s in used[d]]
            stats[(d, sel)] = (statistics.mean(per_seed), statistics.stdev(per_seed))
            allv = [v for s in used[d] for v in theta[(d, sel, s)]]
            ranges[(d, sel)] = (min(allv), max(allv))

    def row(label, sel, pm):
        cells = []
        for d in T8_DATASETS:
            if (d, sel) not in stats:
                cells.append("–")
                continue
            mu, sd = stats[(d, sel)]
            mark = "" if used[d] == MAIN_SEEDS else "*"
            cells.append(f"{mu:.3f}{pm}{sd:.3f}{mark}")
        return [label] + cells

    def seed_label(d):
        return "–" if d not in used else ", ".join(used[d])

    header = ["Datasets"] + T8_DATASETS
    md_rows = [row("θ nhóm, `last`", "last", "±"), row("θ nhóm, `best_test`", "best_test", "±"),
               ["θ bài báo"] + [f"{paper[d]:.2f}" for d in T8_DATASETS],
               ["Seed"] + [seed_label(d) for d in T8_DATASETS]]
    range_rows = [["Min – max giữa 6 scale, `last`"]
                  + [f"{ranges[(d, 'last')][0]:.3f} – {ranges[(d, 'last')][1]:.3f}" if (d, "last") in ranges
                     else "–" for d in T8_DATASETS]]
    fallback = [d for d in used if used[d] != MAIN_SEEDS]
    note = (f"\\* {', '.join(fallback)}: chưa có checkpoint seed 16–18 trên máy chạy script, tạm dùng seed 0–2 "
            "(lượt phụ, cùng cấu hình). Giải nén `e2_outputs_seeds16-25.zip` vào `checkpoints/E2/` rồi chạy lại "
            "`scripts/extract_theta.py` và script này để thay bằng seed 16–18." if fallback else "")
    md = "\n".join([
        "# Bảng 8 tái hiện – Ngưỡng tần số θ đã học", "", HEADER,
        "Nguồn: `results/E2/E2_theta.csv` (trích từ checkpoint E2 bằng `scripts/extract_theta.py`), "
        "số bài báo: `configs/paper_table8.csv`.",
        "θ (`threshold_param` của MSASB) khởi tạo bằng 1,0, mỗi scale phổ một giá trị. θ của một checkpoint "
        "là trung bình 6 scale, rồi lấy mean ± std giữa các seed.", "",
        md_table(header, md_rows), "", md_table(header, range_rows), "", note, ""])
    tex_rows = [[tex_escape(c.replace("`", "")) for c in r] for r in
                [row("θ nhóm, last", "last", "±"), row("θ nhóm, best_test", "best_test", "±")]]
    tex_rows = [[c.replace("±", "$\\pm$").replace("*", "$^*$") for c in r] for r in tex_rows]
    tex_rows.append(["$\\theta$ bài báo"] + [f"{paper[d]:.2f}" for d in T8_DATASETS])
    caption = "Ngưỡng tần số $\\theta$ đã học (trung bình 6 scale), mean $\\pm$ std giữa các seed."
    if fallback:
        caption += " $^*$Seed 0--2."
    tex = tex_table(caption, "tab:table8", header, tex_rows, "l" + "c" * len(T8_DATASETS),
                    midrule_before=(2,))
    write("table8", md, tex)


def main():
    table1()
    table8()
    for sel in SELECTIONS:
        ablation_table(3, TABLE3, "Ablation MSASB", sel)
        ablation_table(4, TABLE4, "Ablation adaptive temperature và multi-head", sel)
        table5(sel)
        table_tsne(sel)


if __name__ == "__main__":
    main()
