# -*- coding: utf-8 -*-
r"""M1 (phần thêm) - LLM sinh lý do gợi ý, có bộ kiểm tra lý do bám đúng dữ kiện.

Nguyên tắc: M1 quyết định món nào được gợi ý (kNN ảnh). LLM CHỈ diễn đạt lại dữ kiện có sẵn trong dishes.csv,
không được thêm thông tin mới. Mọi lý do phải qua verify_reason(); không qua thì dùng lý do mẫu (template).

    python m1_ly_do_llm.py --demo           # chạy thử kiểm tra trên các lý do mẫu
    # nối LLM của nhóm: sửa call_llm() rồi gọi generate(...)
"""
import json, re, sys, argparse
from pathlib import Path
import pandas as pd

PUB = Path("data/public")
ALLERGENS = ["hải sản", "đậu phộng", "gluten", "trứng", "đậu nành", "sữa"]
BANNED = ["giảm cân", "tốt cho sức khỏe", "chữa", "ngon nhất", "tốt nhất", "bổ dưỡng", "ít calo", "nhiều dinh dưỡng"]
AMBIGUOUS = {"giá"}
KEYS = ["ten_mon", "vung_mien", "loai_mon", "vi_chinh", "nguyen_lieu_chinh", "calo_kcal", "gia", "bua_an", "thoi_tiet", "an_chay", "di_ung"]

def load_dishes(path=PUB / "dishes.csv"):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("label")

def facts_for(dishes, label):
    d = dishes.loc[label]
    return {"ten_mon": d["ten_mon"], "vung_mien": d["vung_mien"], "loai_mon": d["loai_mon"], "vi_chinh": d["vi_chinh"],
            "nguyen_lieu_chinh": d["nguyen_lieu_chinh"], "calo_kcal": d["calo_kcal"],
            "gia": f'{d["gia_min_vnd"]}-{d["gia_max_vnd"]}', "bua_an": d["bua_an"], "thoi_tiet": d["thoi_tiet"],
            "an_chay": d["an_chay"], "di_ung": d["di_ung"]}

def similarity_phrase(cos):
    """Chuyển độ giống (cosine tới tâm món) thành chữ; ngưỡng dựa trên phân bố cosine trong ví dụ của M1."""
    return "rất giống" if cos >= 0.80 else ("khá giống" if cos >= 0.65 else "có nét giống")

PROMPT = """Bạn viết lý do gợi ý món ăn cho người dùng Việt Nam.
Người dùng vừa chụp món: {q_name}. Hệ thống gợi ý món: {r_name} (độ giống hình ảnh: {sim}).

DỮ KIỆN MÓN VỪA CHỤP: {q_facts}
DỮ KIỆN MÓN GỢI Ý:   {r_facts}

QUY TẮC (bắt buộc):
1. Viết 1-2 câu tiếng Việt, tự nhiên, thân thiện.
2. CHỈ dùng thông tin trong hai bảng dữ kiện trên. Không thêm hương vị, công dụng sức khỏe, nguồn gốc hay con số nào khác.
3. Câu đầu nói món gợi ý "{sim}" món vừa chụp về hình ảnh. Sau đó nêu 1-2 điểm giống hoặc khác có trong dữ kiện.
4. Chỉ nhắc dị ứng nếu nằm trong trường di_ung của món gợi ý; chỉ nhắc chay nếu an_chay khác 'không'.
5. Không dùng từ so sánh tuyệt đối (ngon nhất, tốt nhất) và không nói về giảm cân, bổ dưỡng.
Trả về JSON đúng dạng: {{"ly_do": "...", "dan_chung": ["<khóa dữ kiện đã dùng>", ...]}} với khóa thuộc {keys}."""

def build_prompt(q_label, r_label, cos, dishes):
    qf, rf = facts_for(dishes, q_label), facts_for(dishes, r_label)
    return PROMPT.format(q_name=qf["ten_mon"], r_name=rf["ten_mon"], sim=similarity_phrase(cos),
                         q_facts=json.dumps(qf, ensure_ascii=False), r_facts=json.dumps(rf, ensure_ascii=False), keys=KEYS)

def template_reason(q_label, r_label, cos, dishes):
    qf, rf = facts_for(dishes, q_label), facts_for(dishes, r_label)
    lo, hi = rf["gia"].split("-")
    s = (f'{rf["ten_mon"]} {similarity_phrase(cos)} {qf["ten_mon"]} về hình ảnh; đây là món {rf["loai_mon"].lower()} vị {rf["vi_chinh"].replace(";", ", ")}, '
         f'giá khoảng {int(lo):,}-{int(hi):,} đồng.'.replace(",", "."))
    return {"ly_do": s, "dan_chung": ["loai_mon", "vi_chinh", "gia"]}

def _nums(text):
    return {re.sub(r"[.,\s]", "", m) for m in re.findall(r"\d[\d.,]*\d|\d", text)}

def verify_reason(reason, q_label, r_label, cos, dishes):
    """-> (ok, danh sách lỗi). Kiểm tra: khóa trích dẫn, số liệu, tên món lạ, dị ứng/chay, từ cấm, độ giống."""
    qf, rf = facts_for(dishes, q_label), facts_for(dishes, r_label)
    text, issues = reason.get("ly_do", ""), []
    low = text.lower()
    if not text.strip(): issues.append("lý do rỗng")
    if len(re.findall(r"[.!?](\s|$)", text)) > 3: issues.append("quá 2-3 câu")
    for k in reason.get("dan_chung", []):
        if k not in KEYS: issues.append(f"khóa trích dẫn không hợp lệ: {k}")
    allowed_nums = _nums(" ".join([qf["calo_kcal"], rf["calo_kcal"], *rf["gia"].split("-"), *qf["gia"].split("-")]))
    for n in _nums(text) - allowed_nums: issues.append(f"con số không có trong dữ kiện: {n}")
    for lab in dishes.index:
        nm = dishes.loc[lab, "ten_mon"]
        if nm.lower() in low and nm not in (qf["ten_mon"], rf["ten_mon"]) and not any(nm.lower() in o.lower() for o in (qf["ten_mon"], rf["ten_mon"])):
            issues.append(f"nhắc món không liên quan: {nm}")
    for a in ALLERGENS:
        if a in low and a not in rf["di_ung"]: issues.append(f"nhắc dị ứng '{a}' không có ở món gợi ý")
    if "chay" in low and rf["an_chay"] == "không": issues.append("nhắc chay nhưng món không có bản chay")
    ing = lambda f: {t.strip() for t in f["nguyen_lieu_chinh"].split(";") if t.strip()}
    vocab = {t.strip() for lab in dishes.index for t in dishes.loc[lab, "nguyen_lieu_chinh"].split(";") if t.strip()}
    own = ing(qf) | ing(rf); names = (qf["ten_mon"] + " " + rf["ten_mon"]).lower()
    own_text = " ".join(own)
    for t in sorted(vocab - own):          # nguyên liệu của món khác bị nhắc cho món này
        if t in AMBIGUOUS or t in own_text:   # bỏ qua từ đa nghĩa ('giá' = giá đỗ/giá tiền) và từ nằm trong cụm nguyên liệu hợp lệ ('gạo' trong 'bột gạo')
            continue
        if re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", low) and t not in names:
            issues.append(f"nguyên liệu '{t}' không có trong dữ kiện của hai món")
    for b in BANNED:
        if b in low: issues.append(f"cụm từ không được phép: '{b}'")
    if not any(sp in low for sp in [similarity_phrase(cos)]): issues.append(f"không nêu đúng mức giống '{similarity_phrase(cos)}'")
    return (not issues), issues

def call_llm(prompt: str) -> str:
    raise NotImplementedError("Nối LLM của nhóm tại đây: nhận prompt, trả về chuỗi JSON {'ly_do':..., 'dan_chung':[...]} (không nộp khóa API vào file).")

def generate(q_label, r_label, cos, dishes, call=call_llm, retries=2):
    """LLM sinh lý do; không qua kiểm tra sau `retries` lần thì dùng lý do mẫu. Trả (reason, nguon)."""
    p = build_prompt(q_label, r_label, cos, dishes)
    for _ in range(retries):
        try:
            r = json.loads(call(p)); ok, _ = verify_reason(r, q_label, r_label, cos, dishes)
            if ok: return r, "llm"
        except Exception:
            pass
    return template_reason(q_label, r_label, cos, dishes), "template"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--samples", default="results/m1/ly_do_llm_mau.json")
    a = ap.parse_args(); dishes = load_dishes()
    if a.demo:
        samples = json.loads(Path(a.samples).read_text(encoding="utf-8")); n_ok = 0
        for s in samples:
            tpl = template_reason(s["mon_that"], s["mon_goi_y"], s["cos"], dishes)
            ok_t, _ = verify_reason(tpl, s["mon_that"], s["mon_goi_y"], s["cos"], dishes)
            ok, iss = verify_reason(s["llm"], s["mon_that"], s["mon_goi_y"], s["cos"], dishes); n_ok += ok
            print(f'{s["mon_that"]} -> {s["mon_goi_y"]}  | LLM mẫu: {"ĐẠT" if ok else "LỖI " + str(iss)} | template: {"ĐẠT" if ok_t else "LỖI"}')
        print(f"\n{n_ok}/{len(samples)} lý do LLM mẫu qua kiểm tra")
        bad = [({"ly_do": "Bánh tét có nét giống bánh pía, giúp giảm cân và chỉ 120 kcal.", "dan_chung": ["calo_kcal"]}, "Banh pia", "Banh tet", 0.645),
               ({"ly_do": "Bún riêu rất giống bánh canh, có tôm và đậu phộng, ngon nhất Hà Nội.", "dan_chung": ["di_ung"]}, "Banh canh", "Bun rieu", 0.883)]
        print("\nKiểm tra các lý do BỊA (phải bị loại):")
        for r, q, rr, c in bad:
            ok, iss = verify_reason(r, q, rr, c, dishes); print(f'  {"LỌT (sai!)" if ok else "bị loại"}: {iss}')
