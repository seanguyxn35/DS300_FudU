r"""Test validate_dishes + recommender bằng dữ liệu GIẢ LẬP (không phải số liệu thật của món).

    ..\.venv\Scripts\python.exe test_recommend.py
"""
import pandas as pd

from recommender import Context, Recommender
from validate_dishes import DISHES, SCHEMA, validate


def fake_dishes():
    """30 dòng hợp lệ về định dạng; vài món được gán thuộc tính khác nhau để test logic."""
    rows = []
    for i, (lab, name) in enumerate(sorted(DISHES.items()), 1):
        rows.append({c: "" for c in SCHEMA} | {
            "dish_id": str(i), "label": lab, "ten_mon": name, "vung_mien": "Nam", "loai_mon": "Bánh",
            "vi_chinh": "ngọt", "nguyen_lieu_chinh": "bột gạo;hành;nấm",
            "calo_kcal": "300", "gia_min_vnd": "20000", "gia_max_vnd": "30000", "bua_an": "ăn vặt",
            "thoi_tiet": "mọi thời tiết", "an_chay": "có", "an_nong_nguoi": "cả hai", "di_ung": "không",
            "mo_ta_ngan": "test", "nguon_calo": "https://example.com", "nguon_gia": "https://example.com/menu",
            "ngay_thu_thap": "2026-10-15",
        })
    df = pd.DataFrame(rows).set_index("label", drop=False)

    def put(label, **kw):
        for col, val in kw.items():
            df.loc[label, col] = val

    soup = dict(loai_mon="Món nước", an_chay="không", an_nong_nguoi="nóng", bua_an="sáng;trưa")
    put("Bun bo Hue", **soup, vung_mien="Trung", vi_chinh="cay;đậm đà", nguyen_lieu_chinh="bún;bò;heo;sả",
        gia_min_vnd="40000", gia_max_vnd="60000", thoi_tiet="lạnh;mưa")
    put("Bun rieu", **soup, vung_mien="Bắc", vi_chinh="chua;đậm đà",
        nguyen_lieu_chinh="bún;cua;cà chua;hành;rau thơm", di_ung="hải sản", thoi_tiet="mưa")
    put("Pho", **soup, vung_mien="Bắc", vi_chinh="đậm đà;thanh", nguyen_lieu_chinh="phở;bò;hành;rau thơm",
        thoi_tiet="lạnh")
    put("Mi quang", **soup, vung_mien="Trung", vi_chinh="đậm đà", nguyen_lieu_chinh="mì;tôm;heo;đậu phộng",
        di_ung="hải sản;đậu phộng")
    put("Com tam", loai_mon="Cơm-Xôi", nguyen_lieu_chinh="gạo;heo;trứng", di_ung="trứng", an_chay="không",
        gia_min_vnd="35000", gia_max_vnd="60000")
    return df.reset_index(drop=True)


def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    assert cond, name


def main():
    df = fake_dishes()
    check("Validator: file giả lập hợp lệ -> 0 lỗi", validate(df) == [])

    bad = df.copy()
    bad.loc[0, "vung_mien"] = "Miền Tây"          # enum lạ
    bad.loc[1, "gia_min_vnd"] = "90000"           # min > max
    bad.loc[2, "calo_kcal"] = "35.000"            # sai định dạng số
    bad.loc[3, "label"] = "Banh Beo"              # label sai chính tả
    bad.loc[4, "nguon_gia"] = ""                  # thiếu nguồn giá
    bad.loc[5, "nguyen_lieu_chinh"] = "bột gạo;thịt bò;hành"   # không nằm trong danh sách
    bad.loc[6, "nguyen_lieu_chinh"] = "bột gạo;hành"           # < 3 nguyên liệu
    bad.loc[7, "nguyen_lieu_chinh"] = "bột gạo;tôm;hành"       # có tôm nhưng di_ung = không
    bad.loc[8, "ngay_thu_thap"] = "tháng 10"                   # sai định dạng ngày
    bad.loc[9, "vi_chinh"] = "chua;cay;mặn;ngọt"               # > 3 vị
    errs = " | ".join(validate(bad))
    for key in ["Miền Tây", "gia_min_vnd > gia_max_vnd", "35.000", "Banh Beo", "'nguon_gia' bắt buộc",
                "['thịt bò']", "'nguyen_lieu_chinh' có 2 giá trị", "chất dị ứng ['hải sản']",
                "'ngay_thu_thap'='tháng 10'", "'vi_chinh' có 4 giá trị"]:
        check(f"Validator bắt lỗi: {key}", key in errs)

    ok = df.copy()
    ok.loc[0, "loai_mon"] = "Ăn vặt-Khác"
    ok.loc[1, "ngay_thu_thap"] = "15/10/2026"     # kiểu Google Sheets tiếng Việt xuất ra
    check("Validator chấp nhận 'Ăn vặt-Khác' và ngày dd/mm/yyyy", validate(ok) == [])

    rec = Recommender(df)
    check("Tự tách tinh bột/đạm từ nguyên liệu",
          rec.dishes["Bun bo Hue"]["tinh_bot"] == {"bún"} and rec.dishes["Bun bo Hue"]["protein_chinh"] == {"bò", "heo"})
    out = rec.recommend([("Bun bo Hue", 0.9)], Context(), k=5)
    labels = [r["label"] for r in out]
    check("Không gợi ý lại chính món đã nhận diện", "Bun bo Hue" not in labels)
    check("Món giống Bún bò Huế nhất là món nước", out[0]["loai_mon"] == "Món nước")
    check("Đa dạng: tối đa 2 món cùng loại", max(pd.Series([r["loai_mon"] for r in out]).value_counts()) <= 2)

    out = rec.recommend([("Bun bo Hue", 0.9)], Context(an_chay=True), k=30)
    check("Ăn chay: không còn món an_chay='không'",
          all(df.set_index("label").loc[r["label"], "an_chay"] != "không" for r in out))

    out = rec.recommend([], Context(ngan_sach=30000), k=30)
    check("Ngân sách 30k: không có món gia_min > 30k",
          all(int(df.set_index("label").loc[r["label"], "gia_min_vnd"]) <= 30000 for r in out))

    out = rec.recommend([("Pho", 0.9)], Context(di_ung=["hải sản"]), k=30)
    check("Dị ứng hải sản: loại Bún riêu", "Bun rieu" not in [r["label"] for r in out])

    out = rec.recommend([("Pho", 0.9)], Context(thoi_tiet="mưa"), k=5)
    check("Trời mưa: Bún riêu (hợp mưa, cùng món nước) đứng đầu", out[0]["label"] == "Bun rieu")
    check("Có lý do kèm gợi ý", all(r["ly_do"] for r in out[:3]))

    out = rec.recommend([("Pho", 0.4), ("Bun bo Hue", 0.35), ("Hu tieu", 0.25)], Context(), k=5)
    check("Top-3 không chắc chắn: loại cả 3 ứng viên khỏi gợi ý",
          not {"Pho", "Bun bo Hue", "Hu tieu"} & {r["label"] for r in out})
    print("\nTất cả test PASS")


if __name__ == "__main__":
    main()
