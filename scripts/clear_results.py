"""Bỏ các dòng kết quả cũ trước khi chạy lại, để CSV (chỉ ghi nối) không bị trộn dòng cũ với dòng mới.

Cách dùng (từ gốc repo):
    python scripts/clear_results.py results/E5/E5_noise.csv                          # bỏ mọi dòng
    python scripts/clear_results.py results/E4/E4_DAMR_ablation.csv --where variant=single_scale dataset=PSM

Bản cũ được giữ ở <file>.bak (ghi đè bản .bak trước đó). File không tồn tại thì bỏ qua.
"""
import argparse
import csv
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows (cp1252) không in được tiếng Việt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--where", nargs="*", default=[], metavar="COT=GIA_TRI",
                    help="chỉ bỏ dòng khớp mọi điều kiện; không có thì bỏ mọi dòng")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        print(f"{args.csv}: chưa có, bỏ qua")
        return
    cond = dict(w.split("=", 1) for w in args.where)

    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    missing = [k for k in cond if k not in fields]
    if missing:
        raise SystemExit(f"{args.csv}: không có cột {missing}")
    keep = [r for r in rows if cond and not all(r[k] == v for k, v in cond.items())]

    shutil.copyfile(args.csv, args.csv + ".bak")
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)
    print(f"{args.csv}: bỏ {len(rows) - len(keep)} dòng, còn {len(keep)} (bản cũ ở {args.csv}.bak)")


if __name__ == "__main__":
    main()
