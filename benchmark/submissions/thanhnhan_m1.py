r"""M1 kNN trên embedding ảnh (content-based) - Thành Nhân

Ý tưởng (ghi chú nộp bài):
  Mỗi món được mô tả bằng embedding CLIP ViT-B/32 của ảnh (đã chuẩn hóa L2, nên cosine = tích vô hướng).
  - Có ảnh vừa chụp (anchor): kNN ở mức ẢNH. Lấy k=10 ảnh Train gần nhất, mỗi ảnh bỏ một phiếu (trọng số = cosine)
    cho món của nó -> điểm "món giống ảnh". k=10 chọn trên tập Validate của ảnh (top-1 80.9%, tốt hơn tâm món 75.6%).
  - Người dùng có lịch sử: hồ sơ = tổng dish_emb của các món đã chấm, trọng số (rating - 3); điểm = cosine hồ sơ - từng món.
  - Người dùng mới và không có ảnh: dùng độ phổ biến (nhiều người chấm >= 4 sao).
  - Theo gợi ý trong HUONG_DAN_TRAIN.md, cộng thêm mức khớp ngữ cảnh (thời tiết, bữa) và độ phổ biến.
    ĐẶT ctx_w = 0 VÀ pop_w = 0 ĐỂ CÓ M1 THUẦN ẢNH (dùng khi làm ablation cho M6).
LƯU Ý: trên dữ liệu giả lập, phần vượt baseline đến từ ngữ cảnh + độ phổ biến; tín hiệu ảnh gần như trung tính (xem báo cáo M1).
Thư viện: numpy, pandas. Không đọc file, không truy cập mạng.
"""
import numpy as np
import pandas as pd  # noqa: F401

from interface import DataBundle, Query, Recommender, split_multi  # noqa: F401


class Model(Recommender):
    name = "M1 kNN trên embedding ảnh"
    author = "Thành Nhân"

    # Giá trị mặc định: k_img chọn trên Validate (ảnh); các trọng số chọn trên dev, làm tròn, không tinh chỉnh vi mô.
    def __init__(self, k_img=10, w_anchor=0.3, w_user=0.3, ctx_w=1.0, pop_w=0.5):
        self.k_img, self.w_anchor, self.w_user, self.ctx_w, self.pop_w = k_img, w_anchor, w_user, ctx_w, pop_w

    def fit(self, data: DataBundle) -> None:
        super().fit(data)
        self.pos = {lab: j for j, lab in enumerate(data.labels)}
        n = len(data.labels)
        likes = data.ratings[data.ratings["rating"] >= 4].groupby("label").size()
        pop = likes.reindex(data.labels, fill_value=0).to_numpy(float)
        self.pop = pop / max(pop.max(), 1.0)
        # kho kNN: chỉ ảnh Train (ảnh anchor thuộc Test nên không bao giờ trùng với kho)
        m = (data.image_index["split"] == "Train").to_numpy()
        self.G = data.image_emb[m]
        self.Gl = np.array([self.pos[l] for l in data.image_index["label"][m]])
        # hồ sơ người dùng -> vector (n_món,) trọng số (rating - 3), chỉ giữ món chấm >= 4 sao
        self.user_w = {}
        for u, g in data.ratings.groupby("user_id"):
            w = np.zeros(n)
            for lab, r in zip(g["label"], g["rating"]):
                if r >= 4:
                    w[self.pos[lab]] = r - 3
            if w.any():
                self.user_w[u] = w
        # ngữ cảnh từng món (tính 1 lần)
        self.d_weather = [split_multi(data.dishes.loc[l, "thoi_tiet"]) for l in data.labels]
        self.d_meal = [split_multi(data.dishes.loc[l, "bua_an"]) for l in data.labels]

    @staticmethod
    def _minmax(x):
        x = np.asarray(x, float)
        return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)

    def _knn_scores(self, v):
        """Phiếu bầu của k ảnh Train gần nhất, gom theo món."""
        s = self.G @ v
        k = min(self.k_img, len(s) - 1)
        idx = np.argpartition(-s, k)[:k]
        out = np.zeros(len(self.pos))
        np.add.at(out, self.Gl[idx], np.maximum(s[idx], 0.0))
        return out

    def _profile_scores(self, user_id):
        w = self.user_w.get(user_id)
        if w is None:
            return None
        vec = w @ self.data.dish_emb
        nrm = np.linalg.norm(vec)
        return None if nrm < 1e-9 else self.data.dish_emb @ (vec / nrm)

    def _context(self, q):
        out = np.zeros(len(self.pos))
        for j in range(len(out)):
            s = 0.0
            if q.thoi_tiet:
                s += 1.0 if q.thoi_tiet in self.d_weather[j] else (0.5 if "mọi thời tiết" in self.d_weather[j] else 0.0)
            if q.bua:
                s += 1.0 if q.bua in self.d_meal[j] else 0.0
            out[j] = s / 2
        return out

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        score = np.zeros(len(self.pos))
        has_image_signal = False
        if query.anchor_image:
            v = self.data.image_vector(query.anchor_image)
            if v is not None and self.w_anchor:
                score += self.w_anchor * self._minmax(self._knn_scores(v))
                has_image_signal = True
        ps = self._profile_scores(query.user_id) if self.w_user else None
        if ps is not None:
            score += self.w_user * self._minmax(ps)
            has_image_signal = True
        if not has_image_signal:            # người dùng mới, không ảnh: dự phòng bằng độ phổ biến
            score += self._minmax(self.pop)
        if self.pop_w:
            score += self.pop_w * self._minmax(self.pop)
        if self.ctx_w and (query.thoi_tiet or query.bua):
            score += self.ctx_w * self._context(query)
        cand = self.data.allowed(query)
        return sorted(cand, key=lambda lab: -score[self.pos[lab]])[:k]
