"""Bước 9: Sinh bộ file để nhóm soạn dishes.csv -> recommend/

- dishes_template.csv : 30 dòng, điền sẵn dish_id, label, ten_mon, loai_mon (UTF-8 BOM để Excel mở đúng dấu)
- DISHES_SCHEMA.md    : quy ước từng cột + bảng loai_mon + danh sách nguyên liệu
                        (sinh từ recommend/validate_dishes.py và recommend/nguyen_lieu.csv)
- samples/<label>.jpg : lưới 4x4 ảnh Train của mỗi món
"""
import sys

import numpy as np
import pandas as pd

from utils import ROOT, contact_sheet, read_manifest

KIT = ROOT / "recommend"
sys.path.insert(0, str(KIT))
from validate_dishes import (COUNT, DISHES, INGREDIENTS_CSV, LOAI_MON, LOAI_MON_MAC_DINH,  # noqa: E402
                             NHOM_NGUYEN_LIEU, PREFILLED, SCHEMA, SEP, load_dishes, load_ingredients)


def main():
    df = read_manifest()
    df = df[df["keep"].astype(str) == "True"]
    counts = df.pivot_table(index="label", columns="split", values="path", aggfunc="count")
    assert set(counts.index) == set(DISHES), "Tên lớp trong dữ liệu khác danh sách DISHES"
    assert set(LOAI_MON_MAC_DINH) == set(DISHES) and set(LOAI_MON_MAC_DINH.values()) <= set(LOAI_MON)
    load_ingredients()  # báo lỗi sớm nếu nguyen_lieu.csv sai
    ing = load_dishes(INGREDIENTS_CSV)

    tpl = pd.DataFrame({c: "" for c in SCHEMA}, index=range(len(DISHES)))
    tpl["dish_id"] = range(1, len(DISHES) + 1)
    tpl["label"] = sorted(DISHES)
    tpl["ten_mon"] = tpl["label"].map(DISHES)
    tpl["loai_mon"] = tpl["label"].map(LOAI_MON_MAC_DINH)
    tpl.to_csv(KIT / "dishes_template.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Quy ước dishes.csv (metadata 30 món)", "",
        "File `dishes.csv` có 30 dòng, mỗi món 1 dòng. Cột `label` là khóa nối với model nhận diện ảnh, "
        "**không được sửa**.", "",
        "## Quy tắc chung",
        f"- Cột nhiều giá trị: ngăn bằng dấu `{SEP}`, không có khoảng trắng thừa, ví dụ `cay{SEP}đậm đà`.",
        "- Cột enum / nhiều giá trị: chỉ dùng đúng các giá trị trong cột *Giá trị cho phép* (viết đúng dấu, đúng hoa/thường).",
        "- Số: chỉ ghi chữ số, không dấu chấm/phẩy ngăn cách (`35000`, không phải `35.000`).",
        "- **Nguồn tách riêng**: link cho calo ở `nguon_calo`, link cho giá ở `nguon_gia` (hiếm trang nào có cả hai). "
        "Giá lấy theo quán bình dân; ghi ngày xem giá vào `ngay_thu_thap` vì giá thay đổi theo thời gian.",
        "- `vung_mien`: theo **xuất xứ** của món (không phải nơi bán nhiều nhất); không rõ xuất xứ thì ghi `Toàn quốc`.",
        "- `loai_mon`: xếp theo **cách ăn, không theo tên món** (Bánh canh → Món nước, Bánh xèo → Bánh). "
        "Đã điền sẵn theo bảng bên dưới, chỉ sửa khi cả nhóm đồng ý.",
        f"- `nguyen_lieu_chinh`: {COUNT['nguyen_lieu_chinh'][0]}–{COUNT['nguyen_lieu_chinh'][1]} nguyên liệu, "
        "**chỉ chọn từ danh sách nguyên liệu bên dưới**. Thiếu thì thêm 1 dòng vào `nguyen_lieu.csv` "
        "(báo cả nhóm), không tự viết kiểu khác (`thịt bò`, `Bò`, `bò viên` → đều ghi `bò`).",
        "- `di_ung`: validator tự suy chất dị ứng từ nguyên liệu (tôm/cua/cá/mực/mắm → hải sản, bột mì → gluten, "
        "trứng, đậu hũ → đậu nành, đậu phộng) và báo lỗi nếu bạn quên ghi. Có thể ghi thêm chất khác (nước chấm, topping).",
        "- Tinh bột và đạm **không nhập tay**: code tự tách từ `nguyen_lieu_chinh` theo cột `nhom` của `nguyen_lieu.csv`.",
        "- Lưu file dạng **CSV UTF-8** (Excel: *Save As → CSV UTF-8*; Google Sheets: *File → Download → CSV*).",
        "- Kiểm tra trước khi nộp: `python validate_dishes.py dishes.csv` phải báo `KHÔNG CÓ LỖI`.", "",
        "## Các cột", "",
        "| Cột | Kiểu | Bắt buộc | Giá trị cho phép | Ý nghĩa | Ví dụ |", "|---|---|---|---|---|---|",
    ]
    for col, (kind, req, allowed, desc, ex) in SCHEMA.items():
        if isinstance(allowed, list):
            allow = " / ".join(allowed)
        elif isinstance(allowed, tuple):
            allow = f"{allowed[0]}–{allowed[1]}" if kind == "int" else f"≤ {allowed[1]} ký tự"
        else:
            allow = "tự do"
        note = " (điền sẵn)" if col in PREFILLED and "điền sẵn" not in desc else ""
        if kind == "ingredient":
            allow = "danh sách nguyên liệu bên dưới"
        elif kind == "date":
            allow = f"YYYY-MM-DD (hoặc dd/mm/yyyy), từ {allowed[0]} đến hôm nay"
        if col in COUNT:
            allow += f" (chọn {COUNT[col][0]}–{COUNT[col][1]})"
        lines.append(f"| `{col}` | {kind} | {'có' if req else 'không'} | {allow} | {desc}{note} | `{ex}` |")
    lines += ["", "## Nhóm món `loai_mon` (xếp theo cách ăn)", "",
              "| Nhóm | Định nghĩa | Các món (điền sẵn) |", "|---|---|---|"]
    for loai, define in LOAI_MON.items():
        mons = ", ".join(DISHES[lab] for lab in sorted(DISHES) if LOAI_MON_MAC_DINH[lab] == loai)
        lines.append(f"| {loai} | {define} | {mons} |")
    lines += ["", "## Danh sách nguyên liệu (`nguyen_lieu.csv`)", "",
              "Thêm nguyên liệu mới: mở `nguyen_lieu.csv`, thêm 1 dòng gồm `nguyen_lieu` (viết thường, có dấu), "
              f"`nhom` (một trong: {', '.join(NHOM_NGUYEN_LIEU)}), `di_ung` nếu có, `ghi_chu` để giải thích.", "",
              "| Nhóm | Nguyên liệu |", "|---|---|"]
    for nhom in NHOM_NGUYEN_LIEU:
        items = [f"{r.nguyen_lieu}" + (f" *({r.di_ung})*" if r.di_ung else "")
                 for r in ing[ing["nhom"] == nhom].itertuples()]
        lines.append(f"| {nhom} | {', '.join(items)} |")
    lines += ["", "*(in nghiêng)* = chất dị ứng tự suy ra. Xem cột `ghi_chu` trong file để biết mỗi tên bao gồm những gì "
              "(vd `heo` gồm thịt, sườn, giò heo; `mắm` là mắm đặc, không tính nước mắm chấm)."]
    lines += ["", "## Số ảnh mỗi món (tham khảo)", "", "| label | Tên món | Train | Validate | Test |",
              "|---|---|---:|---:|---:|"]
    for lab in sorted(DISHES):
        c = counts.loc[lab]
        lines.append(f"| {lab} | {DISHES[lab]} | {c['Train']} | {c['Validate']} | {c['Test']} |")
    lines += ["", "Ảnh mẫu của từng món: thư mục `samples/`."]
    (KIT / "DISHES_SCHEMA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rng = np.random.default_rng(0)
    train = df[df["split"] == "Train"]
    for lab in sorted(DISHES):
        paths = train.loc[train["label"] == lab, "path"].to_numpy()
        pick = sorted(rng.choice(paths, 16, replace=False))
        contact_sheet(pick, [f"{DISHES[lab]}\n{p.split('/')[-1]}" for p in pick],
                      KIT / "samples" / f"{lab}.jpg", cols=4, cell=220)
    print(f"Đã tạo {KIT / 'dishes_template.csv'}, DISHES_SCHEMA.md, samples/ ({len(DISHES)} món)")


if __name__ == "__main__":
    main()
