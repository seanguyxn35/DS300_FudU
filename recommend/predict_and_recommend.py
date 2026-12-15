r"""Demo end-to-end: ảnh -> nhận diện món -> gợi ý món.

    ..\.venv\Scripts\python.exe predict_and_recommend.py anh.jpg --thoi-tiet mưa --bua sáng --ngan-sach 50000
    ..\.venv\Scripts\python.exe predict_and_recommend.py --thoi-tiet nóng --an-chay   # không ảnh, chỉ ngữ cảnh
"""
import argparse
import sys
from pathlib import Path

from recommender import Context, Recommender
from validate_dishes import DISHES, load_dishes, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONF_MIN = 0.5  # top-1 thấp hơn mức này -> coi là chưa chắc, dùng top-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "efficientnet_b0" / "best.pt"))
    ap.add_argument("--dishes", default=str(HERE / "dishes.csv"))
    ap.add_argument("--thoi-tiet", choices=["nóng", "lạnh", "mưa"])
    ap.add_argument("--bua", choices=["sáng", "trưa", "tối", "ăn vặt"])
    ap.add_argument("--vung", choices=["Bắc", "Trung", "Nam"])
    ap.add_argument("--ngan-sach", type=int)
    ap.add_argument("--an-chay", action="store_true")
    ap.add_argument("--di-ung", default="", help="vd: 'hải sản;đậu phộng'")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    if not Path(args.dishes).exists():
        sys.exit(f"Chưa có {args.dishes}. Soạn từ recommend/dishes_template.csv theo DISHES_SCHEMA.md.")
    dishes = load_dishes(args.dishes)
    errors = validate(dishes)
    if errors:
        print("\n".join("LỖI: " + e for e in errors[:20]))
        sys.exit(f"dishes.csv có {len(errors)} lỗi, chạy validate_dishes.py để xem đủ.")

    recognized = []
    if args.image:
        from classifier import DishClassifier  # import muộn: không cần torch khi chỉ gợi ý theo ngữ cảnh

        clf = DishClassifier(args.ckpt)
        if set(clf.classes) != set(DISHES):
            sys.exit("Lớp trong checkpoint khác danh sách món trong dishes.csv")
        top = clf.predict(args.image, topk=3)
        print("Nhận diện:")
        for lab, p in top:
            print(f"  {DISHES[lab]:18s} {p:6.1%}")
        recognized = top[:1] if top[0][1] >= CONF_MIN else top
        if top[0][1] < CONF_MIN:
            print(f"  (độ tin < {CONF_MIN:.0%}: gợi ý dựa trên cả 3 món ứng viên)")

    ctx = Context(thoi_tiet=args.thoi_tiet, bua=args.bua, vung=args.vung, ngan_sach=args.ngan_sach,
                  an_chay=args.an_chay, di_ung=[d.strip() for d in args.di_ung.split(";") if d.strip()])
    recs = Recommender(dishes).recommend(recognized, ctx, k=args.top)
    print("\nGợi ý:" if recs else "\nKhông có món nào thỏa điều kiện lọc (ăn chay / dị ứng / ngân sách).")
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r['ten_mon']:18s} điểm {r['score']:.2f} | {r['gia']} | {r['calo_kcal']} kcal")
        if r["ly_do"]:
            print(f"     lý do: {'; '.join(r['ly_do'])}")


if __name__ == "__main__":
    main()
