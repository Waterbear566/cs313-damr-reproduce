"""Trích ngưỡng tần số θ đã học (Bảng 8 bài báo) từ checkpoint DAMR.

θ là `msasb_blocks.<i>.maasb.threshold_param` trong DAMR/model.py (Multi_Scale_Spectral_Block):
mỗi scale phổ một giá trị, khởi tạo bằng 1.0. Code gốc dùng 6 scale, nên mỗi checkpoint có 6 giá trị θ.

Không cần cài PyTorch: checkpoint là file zip chứa pickle của state_dict, script đọc thẳng bằng
pickle + numpy. Nếu máy có torch thì dùng torch.load.

Cách dùng (từ gốc repo, cần checkpoint E2 trong checkpoints/E2/ hoặc file zip output tải từ Drive):
    python scripts/extract_theta.py                       # seed 0–2 và 16–25, cả model_last.pt và model.pt
    python scripts/extract_theta.py --seeds 16 17 18
    python scripts/extract_theta.py --zip download/e2_outputs_seeds16-25.zip   # đọc thẳng từ zip

Output: results/E2/E2_theta.csv, mỗi dòng một (dataset, seed, checkpoint, block, scale).
"""
import argparse
import csv
import io
import os
import pickle
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT = {"last": "model_last.pt", "best_test": "model.pt"}
DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
          "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


def _load_state_dict_without_torch(path):
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
    prefix = pkl[: -len("data.pkl")]

    def rebuild_tensor(storage, offset, size, stride, *args):
        if not size:
            return storage[offset].copy()
        item = storage.itemsize
        return np.lib.stride_tricks.as_strided(
            storage[offset:], shape=size, strides=[s * item for s in stride]).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild_tensor
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, requires_grad, hooks: data
            if module == "torch" and name in DTYPES:
                return DTYPES[name]
            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            raise pickle.UnpicklingError(f"Không hỗ trợ {module}.{name}")

        def persistent_load(self, pid):
            _, dtype, key, _location, _numel = pid
            return np.frombuffer(z.read(f"{prefix}data/{key}"), dtype=dtype)

    return Unpickler(z.open(pkl)).load()


def load_state_dict(path):
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        to_np = lambda t: t.detach().cpu().numpy()
    except ImportError:
        obj = _load_state_dict_without_torch(path)
        to_np = np.asarray
    sd = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    return {k: to_np(v) for k, v in sd.items() if "threshold_param" in k}, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default=os.path.join(ROOT, "checkpoints", "E2"))
    ap.add_argument("--datasets", nargs="+", default=["PSM", "MSL", "SMD"])
    ap.add_argument("--seeds", nargs="+", default=[str(s) for s in [0, 1, 2] + list(range(16, 26))])
    ap.add_argument("--zip", nargs="*", default=[],
                    help="Đọc thêm checkpoint thẳng từ file zip output Kaggle (vd. e2_outputs_seeds16-25.zip), "
                         "không cần giải nén. Đường dẫn trong zip: checkpoints/E2/<DS>_seed_<s>/saved_models/*.pt")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "E2", "E2_theta.csv"))
    args = ap.parse_args()

    zips = [zipfile.ZipFile(p) for p in args.zip]

    def open_ckpt(d, seed, fname):
        path = os.path.join(args.ckpt_root, f"{d}_seed_{seed}", "saved_models", fname)
        if os.path.exists(path):
            return path
        inner = f"checkpoints/E2/{d}_seed_{seed}/saved_models/{fname}"
        for z in zips:
            if inner in z.NameToInfo:
                return io.BytesIO(z.read(inner))
        return None

    rows, missing = [], []
    for d in args.datasets:
        for seed in args.seeds:
            for sel, fname in CKPT.items():
                path = open_ckpt(d, seed, fname)
                if path is None:
                    missing.append(f"{d}_seed_{seed}/{fname}")
                    continue
                thetas, obj = load_state_dict(path)
                if not thetas:
                    raise SystemExit(f"Không thấy threshold_param trong {path}")
                epoch = obj.get("epoch", "") if isinstance(obj, dict) else ""
                for key, values in sorted(thetas.items()):
                    block = key.split(".")[1]
                    for i, v in enumerate(np.ravel(values)):
                        rows.append({"model": "DAMR", "variant": "full", "dataset": d, "seed": seed,
                                     "selection": sel, "checkpoint_file": fname, "epoch": epoch,
                                     "block": block, "scale": i, "theta": f"{float(v):.6f}"})
    if missing:
        print(f"Thiếu {len(missing)} checkpoint, bỏ qua:", *missing[:5], "..." if len(missing) > 5 else "")
    if not rows:
        raise SystemExit("Không đọc được checkpoint nào.")
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Đã ghi {len(rows)} dòng vào", os.path.relpath(args.out, ROOT))


if __name__ == "__main__":
    main()
