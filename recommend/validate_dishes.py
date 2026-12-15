"""Schema + kiểm tra dishes.csv (metadata 30 món). Chạy độc lập, chỉ cần pandas.

    python validate_dishes.py dishes.csv              # kiểm tra đầy đủ
    python validate_dishes.py dishes_template.csv --structure-only
"""
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

SEP = ";"  # ngăn cách cột nhiều giá trị
INGREDIENTS_CSV = Path(__file__).with_name("nguyen_lieu.csv")  # danh sách nguyên liệu nhóm được phép thêm
NHOM_NGUYEN_LIEU = ["tinh bột", "đạm", "rau-gia vị", "khác"]
DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y")  # Google Sheets/Excel tiếng Việt hay tự đổi sang dd/mm/yyyy
DATE_MIN = date(2025, 1, 1)

# label (= tên thư mục ảnh, khóa nối với model) -> tên món có dấu
DISHES = {
    "Banh beo": "Bánh bèo", "Banh bot loc": "Bánh bột lọc", "Banh can": "Bánh căn",
    "Banh canh": "Bánh canh", "Banh chung": "Bánh chưng", "Banh cuon": "Bánh cuốn",
    "Banh duc": "Bánh đúc", "Banh gio": "Bánh giò", "Banh khot": "Bánh khọt",
    "Banh mi": "Bánh mì", "Banh pia": "Bánh pía", "Banh tet": "Bánh tét",
    "Banh trang nuong": "Bánh tráng nướng", "Banh xeo": "Bánh xèo", "Bun bo Hue": "Bún bò Huế",
    "Bun dau mam tom": "Bún đậu mắm tôm", "Bun mam": "Bún mắm", "Bun rieu": "Bún riêu",
    "Bun thit nuong": "Bún thịt nướng", "Ca kho to": "Cá kho tộ", "Canh chua": "Canh chua",
    "Cao lau": "Cao lầu", "Chao long": "Cháo lòng", "Com tam": "Cơm tấm", "Goi cuon": "Gỏi cuốn",
    "Hu tieu": "Hủ tiếu", "Mi quang": "Mì Quảng", "Nem chua": "Nem chua", "Pho": "Phở",
    "Xoi xeo": "Xôi xéo",
}

# Nhóm món xếp theo CÁCH ĂN, không theo tên món. Mỗi nhóm: định nghĩa.
LOAI_MON = {
    "Món nước": "ăn trong tô có nước dùng, kể cả ít nước (Mì Quảng, Cao lầu) và cháo",
    "Món khô": "bún/mì không có nước dùng, ăn kèm nước chấm hoặc trộn",
    "Bánh": "bánh mặn từ bột gạo/nếp/mì, ăn no như bữa chính hoặc bữa phụ",
    "Cơm-Xôi": "cơm hoặc xôi là phần chính",
    "Cuốn-Gỏi": "cuốn bánh tráng/rau, chấm nước chấm",
    "Canh-Kho": "món ăn kèm cơm: canh, kho",
    "Ăn vặt-Khác": "ăn chơi, ăn vặt, bánh ngọt, đặc sản làm quà; không thuộc các nhóm trên",
}
# Cách xếp đã thống nhất theo quy tắc trên, điền sẵn vào template. Chỉ sửa khi cả nhóm đồng ý.
LOAI_MON_MAC_DINH = {
    "Banh canh": "Món nước", "Bun bo Hue": "Món nước", "Bun mam": "Món nước", "Bun rieu": "Món nước",
    "Hu tieu": "Món nước", "Pho": "Món nước", "Mi quang": "Món nước", "Cao lau": "Món nước",
    "Chao long": "Món nước",
    "Bun thit nuong": "Món khô", "Bun dau mam tom": "Món khô",
    "Banh beo": "Bánh", "Banh bot loc": "Bánh", "Banh can": "Bánh", "Banh chung": "Bánh",
    "Banh cuon": "Bánh", "Banh duc": "Bánh", "Banh gio": "Bánh", "Banh khot": "Bánh", "Banh mi": "Bánh",
    "Banh tet": "Bánh", "Banh xeo": "Bánh",
    "Com tam": "Cơm-Xôi", "Xoi xeo": "Cơm-Xôi",
    "Goi cuon": "Cuốn-Gỏi",
    "Ca kho to": "Canh-Kho", "Canh chua": "Canh-Kho",
    "Nem chua": "Ăn vặt-Khác", "Banh pia": "Ăn vặt-Khác", "Banh trang nuong": "Ăn vặt-Khác",
}

DI_UNG = ["hải sản", "đậu phộng", "gluten", "trứng", "đậu nành", "sữa", "không"]

# name: (kiểu, bắt buộc, giá trị cho phép hoặc (min, max), mô tả, ví dụ)
SCHEMA = {
    "dish_id": ("int", True, (1, 30), "Số thứ tự 1–30 (điền sẵn)", "1"),
    "label": ("key", True, None, "Tên thư mục ảnh, khóa nối với model (điền sẵn, KHÔNG sửa)", "Bun bo Hue"),
    "ten_mon": ("text", True, None, "Tên món tiếng Việt có dấu (điền sẵn)", "Bún bò Huế"),
    "vung_mien": ("enum", True, ["Bắc", "Trung", "Nam", "Toàn quốc"],
                  "Vùng miền theo XUẤT XỨ của món; không rõ xuất xứ thì ghi Toàn quốc", "Trung"),
    "tinh_thanh_goc": ("text", False, None, "Tỉnh/thành nổi tiếng với món", "Huế"),
    "loai_mon": ("enum", True, list(LOAI_MON),
                 "Nhóm món, xếp theo CÁCH ĂN không theo tên (điền sẵn theo bảng, chỉ sửa khi cả nhóm đồng ý)",
                 "Món nước"),
    "vi_chinh": ("multi", True, ["chua", "cay", "mặn", "ngọt", "béo", "đậm đà", "thanh", "đắng"],
                 "Vị nổi bật", "cay;đậm đà"),
    "nguyen_lieu_chinh": ("ingredient", True, None,
                          "Nguyên liệu chính, chỉ chọn từ nguyen_lieu.csv (thiếu thì thêm vào file đó)",
                          "bún;bò;heo;sả;mắm"),
    "calo_kcal": ("int", True, (50, 2000), "Ước lượng calo cho 1 khẩu phần (kcal)", "550"),
    "khau_phan_g": ("int", False, (50, 2000), "Khối lượng 1 khẩu phần (gram)", "600"),
    "gia_min_vnd": ("int", True, (5000, 500000), "Giá thấp nhất 1 phần ở quán bình dân (VND)", "35000"),
    "gia_max_vnd": ("int", True, (5000, 500000), "Giá cao nhất 1 phần ở quán bình dân (VND)", "60000"),
    "bua_an": ("multi", True, ["sáng", "trưa", "tối", "ăn vặt"], "Bữa thường ăn", "sáng;trưa"),
    "thoi_tiet": ("multi", True, ["nóng", "lạnh", "mưa", "mọi thời tiết"], "Thời tiết phù hợp", "lạnh;mưa"),
    "an_chay": ("enum", True, ["không", "có", "có phiên bản chay"], "Món có ăn chay được không", "có phiên bản chay"),
    "an_nong_nguoi": ("enum", True, ["nóng", "nguội", "cả hai"], "Ăn nóng hay nguội", "nóng"),
    "di_ung": ("multi", True, DI_UNG,
               "Chất dễ gây dị ứng có trong món (phải gồm cả chất suy ra từ nguyên liệu)", "hải sản"),
    "mo_ta_ngan": ("text", True, (0, 200), "Mô tả ngắn ≤ 200 ký tự", "Bún sợi to, nước dùng hầm xương..."),
    "nguon_calo": ("url", True, None, "Link nguồn cho calo (nhiều link ngăn bằng ;)", "https://..."),
    "nguon_gia": ("url", True, None, "Link nguồn cho giá: menu quán, app giao đồ ăn, bài báo (ngăn bằng ;)",
                  "https://..."),
    "ngay_thu_thap": ("date", True, (DATE_MIN, None),
                      "Ngày lấy giá (giá thay đổi theo thời gian), dạng YYYY-MM-DD", "2026-10-15"),
    "nguoi_nhap": ("text", False, None, "Người nhập (để chia việc)", "An"),
}
PREFILLED = ["dish_id", "label", "ten_mon", "loai_mon"]
COUNT = {"vi_chinh": (1, 3), "nguyen_lieu_chinh": (3, 6)}  # số giá trị cho phép trong cột nhiều giá trị


def split_multi(value):
    return [v.strip() for v in str(value).split(SEP) if v.strip()]


def load_dishes(path):
    """Đọc dishes.csv chuẩn hóa (UTF-8, có/không BOM), mọi ô là chuỗi đã strip."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return df.apply(lambda c: c.str.strip())


def load_ingredients(path=INGREDIENTS_CSV):
    """nguyen_lieu.csv -> {nguyên liệu: (nhóm, {chất dị ứng})}. Báo lỗi ngay nếu chính file này sai."""
    df = load_dishes(path)
    out = {}
    for i, r in df.iterrows():
        tag = f"{path.name} dòng {i + 2} ('{r['nguyen_lieu']}')"
        if r["nguyen_lieu"] in out:
            raise ValueError(f"{tag}: trùng nguyên liệu")
        if r["nhom"] not in NHOM_NGUYEN_LIEU:
            raise ValueError(f"{tag}: nhom phải thuộc {NHOM_NGUYEN_LIEU}")
        allergens = set(split_multi(r["di_ung"]))
        if allergens - set(DI_UNG):
            raise ValueError(f"{tag}: di_ung lạ {sorted(allergens - set(DI_UNG))}")
        out[r["nguyen_lieu"]] = (r["nhom"], allergens)
    return out


def parse_date(value):
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def validate(df, structure_only=False, ingredients=None):
    errors = []
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        errors.append(f"Thiếu cột: {missing}")
    extra = [c for c in df.columns if c not in SCHEMA]
    if extra:
        errors.append(f"Cột lạ (sai tên?): {extra}")
    if len(df) != len(DISHES):
        errors.append(f"Cần đúng {len(DISHES)} dòng, đang có {len(df)}")
    if "label" in df:
        labels = set(df["label"])
        if labels != set(DISHES):
            errors.append(f"label thiếu: {sorted(set(DISHES) - labels)} | label lạ: {sorted(labels - set(DISHES))}")
        dup = df["label"][df["label"].duplicated()].tolist()
        if dup:
            errors.append(f"label trùng: {dup}")
    if structure_only or missing:
        return errors

    ingredients = ingredients if ingredients is not None else load_ingredients()
    for i, row in df.iterrows():
        tag = f"Dòng {i + 2} ({row.get('label', '?')})"
        for col, (kind, required, allowed, _, _) in SCHEMA.items():
            val = row[col]
            if not val:
                if required:
                    errors.append(f"{tag}: '{col}' bắt buộc nhưng đang trống")
                continue
            if kind == "int":
                try:
                    num = int(val)
                except ValueError:
                    errors.append(f"{tag}: '{col}' phải là số nguyên, đang là '{val}'")
                    continue
                if not allowed[0] <= num <= allowed[1]:
                    errors.append(f"{tag}: '{col}'={num} ngoài khoảng {allowed}")
            elif kind == "enum" and val not in allowed:
                errors.append(f"{tag}: '{col}'='{val}' không thuộc {allowed}")
            elif kind == "multi" and allowed:
                bad = [v for v in split_multi(val) if v not in allowed]
                if bad:
                    errors.append(f"{tag}: '{col}' có giá trị lạ {bad}; cho phép {allowed}")
            elif kind == "ingredient":
                bad = [v for v in split_multi(val) if v not in ingredients]
                if bad:
                    errors.append(f"{tag}: '{col}' có nguyên liệu không nằm trong {INGREDIENTS_CSV.name}: {bad} "
                                  "(dùng đúng tên trong danh sách, hoặc thêm dòng mới vào file đó)")
            elif kind == "text" and allowed and len(val) > allowed[1]:
                errors.append(f"{tag}: '{col}' dài {len(val)} > {allowed[1]} ký tự")
            elif kind == "url":
                bad = [u for u in split_multi(val) if not u.startswith(("http://", "https://"))]
                if bad:
                    errors.append(f"{tag}: '{col}' không phải URL: {bad}")
            elif kind == "date":
                d = parse_date(val)
                if d is None:
                    errors.append(f"{tag}: '{col}'='{val}' phải dạng YYYY-MM-DD (hoặc dd/mm/yyyy)")
                elif not allowed[0] <= d <= date.today():
                    errors.append(f"{tag}: '{col}'={d} phải từ {allowed[0]} đến hôm nay")
            if col in COUNT:
                n, (lo, hi) = len(split_multi(val)), COUNT[col]
                if not lo <= n <= hi:
                    errors.append(f"{tag}: '{col}' có {n} giá trị, cần {lo}–{hi}")
            if kind in ("multi", "ingredient"):
                vals = split_multi(val)
                if len(vals) != len(set(vals)):
                    errors.append(f"{tag}: '{col}' có giá trị lặp {vals}")
        if row["label"] in DISHES and row["ten_mon"] != DISHES[row["label"]]:
            errors.append(f"{tag}: ten_mon '{row['ten_mon']}' khác tên chuẩn '{DISHES[row['label']]}'")
        try:
            if int(row["gia_min_vnd"]) > int(row["gia_max_vnd"]):
                errors.append(f"{tag}: gia_min_vnd > gia_max_vnd")
        except ValueError:
            pass
        di_ung = split_multi(row["di_ung"])
        if "không" in di_ung and len(di_ung) > 1:
            errors.append(f"{tag}: 'di_ung' có 'không' cùng giá trị khác {di_ung}")
        implied = {a for v in split_multi(row["nguyen_lieu_chinh"]) for a in ingredients.get(v, ("", set()))[1]}
        if implied - set(di_ung):
            errors.append(f"{tag}: nguyên liệu có chất dị ứng {sorted(implied - set(di_ung))} "
                          f"nhưng 'di_ung' chưa ghi (đang là '{row['di_ung']}')")
    return errors


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    errors = validate(load_dishes(sys.argv[1]), structure_only="--structure-only" in sys.argv)
    for e in errors:
        print("LỖI:", e)
    print(f"\n{'KHÔNG CÓ LỖI' if not errors else f'{len(errors)} lỗi'} - {sys.argv[1]}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
