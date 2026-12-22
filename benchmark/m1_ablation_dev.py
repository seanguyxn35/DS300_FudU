# -*- coding: utf-8 -*-
r"""M1 - Ablation trên dev: phần ẢNH đóng góp gì khi đã có ngữ cảnh + độ phổ biến? (bootstrap cặp, 2000 lần)
Chạy trong thư mục benchmark\:   python m1_ablation_dev.py       (cho cùng kết quả khi chạy lại: seed cố định)
Khi có dữ liệu khảo sát thật, chỉ cần giải nén đè data\public\ rồi chạy lại, không sửa code.

Nguyên tắc: mỗi biến thể "bỏ ảnh" CHỈ khác bản nộp ở số hạng ảnh. Nhánh dự phòng bằng độ phổ biến trong
recommend() được bật/tắt theo đúng bản nộp, không theo biến thể. Nếu để biến thể tự bật nhánh này thì trọng số
phổ biến của nó bị tăng thêm 1.0 so với bản nộp, và phép so sánh không còn tách riêng được phần ảnh.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ndcg_at_k, queries_path, GROUPS
from interface import load_bundle, load_queries
from submissions.thanhnhan_m1 import ModelAnh as M1
from submissions.baseline_popular import Model as Pop
from submissions.m0_metadata import Model as M0


class BoAnh(M1):
    """Bản nộp, bỏ bớt số hạng ảnh (anchor và/hoặc hồ sơ); mọi thành phần khác giữ nguyên."""
    def __init__(self, bo_anchor=False, bo_ho_so=False):
        super().__init__()
        self.bo_anchor, self.bo_ho_so = bo_anchor, bo_ho_so

    def recommend(self, q, k=5):
        score = np.zeros(len(self.pos))
        co_tin_hieu = False                      # theo bản nộp, kể cả khi biến thể bỏ số hạng đó
        v = self.data.image_vector(q.anchor_image) if q.anchor_image else None
        if v is not None:
            co_tin_hieu = True
            if not self.bo_anchor:
                score += self.w_anchor * self._minmax(self._knn_scores(v))
        ps = self._profile_scores(q.user_id)
        if ps is not None:
            co_tin_hieu = True
            if not self.bo_ho_so:
                score += self.w_user * self._minmax(ps)
        if not co_tin_hieu:
            score += self._minmax(self.pop)
        score += self.pop_w * self._minmax(self.pop)
        if q.thoi_tiet or q.bua:
            score += self.ctx_w * self._context(q)
        return sorted(self.data.allowed(q), key=lambda lab: -score[self.pos[lab]])[:k]


data = load_bundle(); Q = load_queries(queries_path("dev"))
def per_query(m):
    m.fit(data); out = {g: [] for g in GROUPS}
    for q, gains, grp in Q: out[grp].append(ndcg_at_k(m.recommend(q, 5), gains))
    return {g: np.array(v) for g, v in out.items()}
tot = lambda pq: float(np.mean([pq[g].mean() for g in GROUPS]))
def boot(a, b, groups=GROUPS, n=2000, seed=0):
    r = np.random.default_rng(seed); d = []
    for _ in range(n):
        d.append(np.mean([(a[g][i] - b[g][i]).mean() for g in groups for i in [r.integers(0, len(a[g]), len(a[g]))]]))
    return np.percentile(d, [2.5, 97.5])

V = {
 "Baseline phổ biến": Pop(),
 "M0 metadata": M0(),
 "M1 thuần ảnh (không ngữ cảnh, không phổ biến)": M1(w_anchor=1.0, w_user=1.0, ctx_w=0.0, pop_w=0.0),
 "KHÔNG ảnh: chỉ ngữ cảnh + phổ biến": BoAnh(bo_anchor=True, bo_ho_so=True),
 "M1 mặc định (bản nộp)": M1(),
 "M1 mặc định, bỏ ảnh vừa chụp": BoAnh(bo_anchor=True),
 "M1 mặc định, bỏ hồ sơ ảnh người dùng": BoAnh(bo_ho_so=True),
}
P = {k: per_query(m) for k, m in V.items()}
noimg = P["KHÔNG ảnh: chỉ ngữ cảnh + phổ biến"]; pop = P["Baseline phổ biến"]; m0 = P["M0 metadata"]; full = P["M1 mặc định (bản nộp)"]

# kiểm tra: BoAnh không bỏ gì phải cho kết quả y hệt bản nộp
chk = per_query(BoAnh())
assert all(np.array_equal(chk[g], full[g]) for g in GROUPS), "BoAnh() khác bản nộp"

rows = []
for k, pq in P.items():
    d1, d2, d3 = boot(pq, noimg), boot(pq, pop), boot(pq, m0)
    d4 = boot(pq, noimg, groups=["scenario"])
    rows.append({"bien_the": k, "diem": tot(pq), "cu": pq["warm"].mean(), "moi": pq["cold"].mean(), "tinh_huong": pq["scenario"].mean(),
                 "hon_khong_anh": tot(pq) - tot(noimg), "ci_lo_khong_anh": d1[0], "ci_hi_khong_anh": d1[1],
                 "hon_pho_bien": tot(pq) - tot(pop), "ci_lo_pho_bien": d2[0], "ci_hi_pho_bien": d2[1],
                 "hon_m0": tot(pq) - tot(m0), "ci_lo_m0": d3[0], "ci_hi_m0": d3[1],
                 "th_hon_khong_anh": pq["scenario"].mean() - noimg["scenario"].mean(), "th_ci_lo": d4[0], "th_ci_hi": d4[1]})
df = pd.DataFrame(rows); out = Path("results/m1"); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "ablation_dev.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(df.round(3).T.to_string())
