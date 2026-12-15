"""Gợi ý món dựa trên nội dung (content-based) từ dishes.csv.

- Lọc cứng (an toàn / tiền): ăn chay, dị ứng, ngân sách.
- Điểm = 0.6 x độ giống món vừa nhận diện + 0.4 x mức khớp ngữ cảnh (thời tiết, bữa, vùng).
- Đa dạng: tối đa MAX_PER_TYPE món cùng loai_mon trong kết quả.
- tinh_bot / protein_chinh không nhập tay mà tách từ nguyen_lieu_chinh theo nhóm trong nguyen_lieu.csv.
"""
from dataclasses import dataclass, field

from validate_dishes import load_ingredients, split_multi

# Trọng số độ giống giữa 2 món (tổng = 1)
SIM_WEIGHTS = {"vi_chinh": 0.30, "nguyen_lieu_chinh": 0.20, "protein_chinh": 0.15,
               "tinh_bot": 0.10, "loai_mon": 0.15, "vung_mien": 0.10}
W_SIM, W_CONTEXT = 0.6, 0.4
MAX_PER_TYPE = 2
MULTI = ["vi_chinh", "nguyen_lieu_chinh", "bua_an", "thoi_tiet", "di_ung"]
DERIVED = {"tinh_bot": "tinh bột", "protein_chinh": "đạm"}  # cột suy ra -> nhóm nguyên liệu


@dataclass
class Context:
    thoi_tiet: str | None = None    # nóng / lạnh / mưa
    bua: str | None = None          # sáng / trưa / tối / ăn vặt
    vung: str | None = None         # Bắc / Trung / Nam
    ngan_sach: int | None = None    # VND cho 1 phần
    an_chay: bool = False
    di_ung: list[str] = field(default_factory=list)


def format_price(lo, hi):
    text = f"{lo:,}đ" if lo == hi else f"{lo:,}–{hi:,}đ"
    return text.replace(",", ".")


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


class Recommender:
    def __init__(self, dishes_df, ingredients=None):
        ingredients = ingredients if ingredients is not None else load_ingredients()
        self.dishes = {}
        for r in dishes_df.to_dict("records"):
            d = dict(r)
            for col in MULTI:
                d[col] = set(split_multi(r[col])) - {"không"}
            for col, nhom in DERIVED.items():
                d[col] = {v for v in d["nguyen_lieu_chinh"] if ingredients.get(v, ("",))[0] == nhom}
            for col in ("gia_min_vnd", "gia_max_vnd", "calo_kcal"):
                d[col] = int(r[col])
            self.dishes[r["label"]] = d

    def similarity(self, a, b):
        da, db = self.dishes[a], self.dishes[b]
        s = 0.0
        for col, w in SIM_WEIGHTS.items():
            s += w * (jaccard(da[col], db[col]) if isinstance(da[col], set) else float(da[col] == db[col]))
        return s

    def _passes(self, d, ctx):
        if ctx.an_chay and d["an_chay"] == "không":
            return False
        if set(ctx.di_ung) & d["di_ung"]:
            return False
        if ctx.ngan_sach is not None and d["gia_min_vnd"] > ctx.ngan_sach:
            return False
        return True

    def _context(self, d, ctx):
        checks, reasons = [], []
        if ctx.thoi_tiet:
            ok = ctx.thoi_tiet in d["thoi_tiet"] or "mọi thời tiết" in d["thoi_tiet"]
            checks.append(ok)
            if ok:
                reasons.append(f"hợp trời {ctx.thoi_tiet}")
        if ctx.bua:
            ok = ctx.bua in d["bua_an"]
            checks.append(ok)
            if ok:
                reasons.append(f"hợp bữa {ctx.bua}")
        if ctx.vung:
            ok = d["vung_mien"] in (ctx.vung, "Toàn quốc")
            checks.append(ok)
            if ok:
                reasons.append("món phổ biến toàn quốc" if d["vung_mien"] == "Toàn quốc"
                               else f"món miền {d['vung_mien']}")
        return (sum(checks) / len(checks) if checks else 0.0), reasons

    def _similar_reasons(self, d, ref):
        r = self.dishes[ref]
        reasons = []
        if d["vi_chinh"] & r["vi_chinh"]:
            reasons.append("cùng vị " + ", ".join(sorted(d["vi_chinh"] & r["vi_chinh"])))
        if d["protein_chinh"] & r["protein_chinh"]:
            reasons.append("cùng có " + ", ".join(sorted(d["protein_chinh"] & r["protein_chinh"])))
        if d["loai_mon"] == r["loai_mon"]:
            reasons.append(f"cùng loại {d['loai_mon'].lower()}")
        return reasons

    def recommend(self, recognized=None, ctx=None, k=5):
        """recognized: [(label, prob), ...] từ classifier (có thể rỗng). Trả về list dict đã xếp hạng."""
        ctx = ctx or Context()
        recognized = [(lab, p) for lab, p in (recognized or []) if lab in self.dishes]
        total_p = sum(p for _, p in recognized) or 1.0
        exclude = {lab for lab, _ in recognized}
        ref = recognized[0][0] if recognized else None

        scored = []
        for lab, d in self.dishes.items():
            if lab in exclude or not self._passes(d, ctx):
                continue
            # Độ giống trung bình có trọng số theo xác suất của các món ứng viên
            sim = sum(p * self.similarity(lab, r) for r, p in recognized) / total_p if recognized else 0.0
            ctx_score, ctx_reasons = self._context(d, ctx)
            has_ctx = any([ctx.thoi_tiet, ctx.bua, ctx.vung])
            if recognized and has_ctx:
                score = W_SIM * sim + W_CONTEXT * ctx_score
            else:
                score = sim if recognized else ctx_score
            reasons = (self._similar_reasons(d, ref) if ref else []) + ctx_reasons
            if ctx.ngan_sach is not None:
                reasons.append("trong ngân sách")
            if ctx.an_chay:
                reasons.append("ăn chay được" if d["an_chay"] == "có" else "có phiên bản chay")
            scored.append({"label": lab, "ten_mon": d["ten_mon"], "score": round(score, 4),
                           "similarity": round(sim, 4), "context": round(ctx_score, 4),
                           "gia": format_price(d["gia_min_vnd"], d["gia_max_vnd"]),
                           "calo_kcal": d["calo_kcal"], "loai_mon": d["loai_mon"], "ly_do": reasons})
        scored.sort(key=lambda x: (-x["score"], x["label"]))

        out, per_type = [], {}
        for s in scored:
            if per_type.get(s["loai_mon"], 0) < MAX_PER_TYPE:
                out.append(s)
                per_type[s["loai_mon"]] = per_type.get(s["loai_mon"], 0) + 1
            if len(out) == k:
                break
        return out
