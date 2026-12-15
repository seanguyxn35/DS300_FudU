r"""Kiểm thử model nhận diện món (chưa cần dishes.csv).

    ..\.venv\Scripts\python.exe predict.py anh1.jpg anh2.png              # vài ảnh bất kỳ
    ..\.venv\Scripts\python.exe predict.py D:\anh_chup\                   # cả thư mục
    ..\.venv\Scripts\python.exe predict.py ..\kaggle_upload\Test --sample 2 --sheet ket_qua.jpg

Nếu ảnh nằm trong thư mục mang tên món (vd Test/Pho/1.jpg) thì so với nhãn thật và tính accuracy.
"""
import argparse
import random
import sys
from pathlib import Path

from classifier import DishClassifier
from validate_dishes import DISHES

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cleaning"))
from utils import contact_sheet  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONF_MIN = 0.5


def collect(paths, sample, seed):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
            if sample:  # lấy `sample` ảnh mỗi thư mục con (mỗi món)
                rng = random.Random(seed)
                by_dir = {}
                for f in found:
                    by_dir.setdefault(f.parent, []).append(f)
                found = [f for d in sorted(by_dir) for f in rng.sample(by_dir[d], min(sample, len(by_dir[d])))]
            files += found
        elif p.is_file():
            files.append(p)
        else:
            print(f"Bỏ qua (không tồn tại): {p}")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="ảnh hoặc thư mục")
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "efficientnet_b0" / "best.pt"))
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--sample", type=int, default=0, help="với thư mục: lấy N ảnh ngẫu nhiên mỗi món")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", help="lưu lưới ảnh kèm dự đoán ra file .jpg")
    args = ap.parse_args()

    files = collect(args.paths, args.sample, args.seed)
    if not files:
        sys.exit("Không tìm thấy ảnh nào.")
    clf = DishClassifier(args.ckpt)
    print(f"Model: {args.ckpt} | {len(files)} ảnh\n")

    n_known = n_correct = 0
    captions = []
    for f in files:
        top = clf.predict(f, topk=args.topk)
        label, prob = top[0]
        truth = f.parent.name if f.parent.name in DISHES else None
        mark = ""
        if truth:
            n_known += 1
            n_correct += label == truth
            mark = "ĐÚNG" if label == truth else f"SAI (thật: {DISHES[truth]})"
        warn = "  [chưa chắc]" if prob < CONF_MIN else ""
        others = ", ".join(f"{DISHES[lab]} {p:.0%}" for lab, p in top[1:])
        print(f"{f.name:28s} -> {DISHES[label]:18s} {prob:6.1%}{warn}  | {others}  {mark}")
        verdict = ("ĐÚNG " if truth == label else "SAI ") if truth else ""  # Arial không có glyph ✔/✘
        captions.append(f"{verdict}{DISHES[label]} {prob:.0%}\n"
                        f"{('thật: ' + DISHES[truth]) if truth and truth != label else f.name}")

    if n_known:
        print(f"\nAccuracy trên {n_known} ảnh có nhãn: {n_correct / n_known:.1%} ({n_correct}/{n_known})")
    if args.sheet:
        contact_sheet([str(f.resolve()) for f in files], captions, args.sheet, cols=6, cell=200)
        print(f"Đã lưu lưới ảnh: {Path(args.sheet).resolve()}")


if __name__ == "__main__":
    main()
