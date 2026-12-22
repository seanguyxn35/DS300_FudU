r"""Đổi file CSV câu trả lời Google Form (tạo bằng tao_form.gs) -> out/users.csv, ratings.csv, scenarios.csv.

    ..\.venv\Scripts\python.exe chuyen_doi.py cau_tra_loi.csv
Sau đó, từ benchmark\ : build_data.py --survey ..\survey\out
"""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CONSENT = "Bạn từ 18 tuổi trở lên và đồng ý tham gia khảo sát?"
SCENARIO = re.compile(r"^[A-D]\d\. Trời (.+?), bữa (.+?), tối đa ([\d.]+)đ(?:, gần đây vừa ăn (.+?))?\. Bạn chọn món nào\?$")
RATING = re.compile(r"^Chấm điểm món ăn \(\d/3\) \[(.+)\]$")


def money(text):
    return int(re.sub(r"\D", "", text))


def options(text):  # CSV từ Google Sheets ngăn bằng ',', CSV tải thẳng từ Form ngăn bằng ';'
    return [x.strip() for x in re.split(r"[;,]", text) if x.strip()]


def convert(rows, label):
    users, ratings, scenarios = [], [], []
    for r in rows:
        if r.get(CONSENT, "Đồng ý") != "Đồng ý":  # form không có câu đồng ý: main() đã cảnh báo
            continue
        uid = f"KS{len(users) + 1:03d}"
        allergy = [x.lower() for x in options(r["Bạn dị ứng với thực phẩm nào?"]) if x != "Không dị ứng"]
        users.append((uid, r["Khẩu vị của bạn gần với miền nào nhất?"], r["Bạn có ăn chay không?"].lower(),
                      ";".join(allergy) or "không", money(r["Bạn thường chi tối đa bao nhiêu cho một phần ăn?"])))
        for col, value in r.items():
            if not value:
                continue
            if m := RATING.match(col):
                if value != "Chưa ăn":
                    ratings.append((uid, label[m[1]], int(value)))
            elif m := SCENARIO.match(col):
                scenarios.append((uid, m[1], m[2], money(m[3]), label[m[4]] if m[4] else "",
                                  ";".join(label[x] for x in options(value))))
    return users, ratings, scenarios


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(HERE.parent / "recommend" / "dishes.csv", encoding="utf-8-sig", newline="") as f:
        label = {r["ten_mon"]: r["label"] for r in csv.DictReader(f)}
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("File không có câu trả lời nào.")
    n_dish, n_sc = sum(bool(RATING.match(c)) for c in rows[0]), sum(bool(SCENARIO.match(c)) for c in rows[0])
    if (n_dish, n_sc) != (30, 16):
        sys.exit(f"Tìm thấy {n_dish}/30 cột món, {n_sc}/16 cột tình huống. Tiêu đề câu hỏi trong form đã bị sửa?")
    if CONSENT not in rows[0]:
        print("CẢNH BÁO: file không có cột câu hỏi đồng ý, coi mọi người là đã đồng ý.")
    users, ratings, scenarios = convert(rows, label)
    by_user = {}
    for uid, _, rating in ratings:
        by_user.setdefault(uid, []).append(rating)
    # straight-lining: chấm ≥10 món cùng 1 điểm thì loại hẳn người đó (nhóm quyết định 2026-12-22)
    same = {u for u, v in by_user.items() if len(v) >= 10 and len(set(v)) == 1}
    if same:
        print(f"Loại {len(same)} người chấm mọi món cùng 1 điểm:", ", ".join(sorted(same)))
        users, ratings, scenarios = ([x for x in t if x[0] not in same] for t in (users, ratings, scenarios))

    OUT.mkdir(exist_ok=True)
    for name, header, data in [
            ("users.csv", "user_id,vung,an_chay,di_ung,ngan_sach", users),
            ("ratings.csv", "user_id,label,rating", ratings),
            ("scenarios.csv", "user_id,thoi_tiet,bua,ngan_sach,anchor_label,chon", scenarios)]:
        with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([header.split(","), *data])
    print(f"{len(rows)} câu trả lời, giữ {len(users)} người, {len(ratings)} đánh giá, {len(scenarios)} tình huống -> {OUT}")


if __name__ == "__main__":
    main()
