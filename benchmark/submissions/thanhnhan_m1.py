r"""M1 Content-based: cosine 30x30 trên embedding món (dish_emb) - Thành Nhân

Bản CHÍNH (class Model):
  Ý tưởng: món i và j giống nhau nếu embedding ảnh trung bình của chúng gần nhau (CLIP ViT-B/32, cosine).
  Người dùng thích món nào thì nên được gợi ý các món giống món đó.
  Đầu vào: data.dish_emb (30 x 512) và data.ratings (rating >= 4 là "thích", trọng số = rating - 3).
  Điểm món j của user u = sum_i w_ui * sim(i, j) / sum_i w_ui, chỉ lấy n_neighbors món giống j nhất trong sim.
  Người dùng mới (chưa thích món nào): dùng độ phổ biến (số người chấm >= 4 sao).
  Tham số: n_neighbors (số món gần nhất giữ lại), center (trừ vector trung bình trước khi tính cosine).

Bản MỞ RỘNG (class ModelAnh): kNN ở mức ảnh + ngữ cảnh + độ phổ biến, là bản đã nộp trước đó, giữ nguyên.
  evaluate.py chỉ chấm class Model; ModelAnh dùng cho m1_ablation_dev.py và các phân tích ảnh.
Thư viện: numpy, pandas. Không đọc file, không truy cập mạng.
"""
import numpy as np
import pandas as pd  # noqa: F401

from interface import DataBundle, Query, Recommender, split_multi  # noqa: F401


class Model(Recommender):
    name = "M1 Cosine 30x30 trên dish_emb"
    author = "Thành Nhân"

    # Giá trị mặc định: ghi lại sau khi chạy chay_phuong_phap.py --grid (chọn trên dev).
    def __init__(self, n_neighbors=5, center=False):
        self.n_neighbors, self.center = n_neighbors, center

    def fit(self, data: DataBundle) -> None:
        super().fit(data)
        n = len(data.labels)
        self.pos = {lab: j for j, lab in enumerate(data.labels)}
        E = np.asarray(data.dish_emb, float)
        if self.center:
            E = E - E.mean(axis=0, keepdims=True)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        C = E @ E.T
        np.fill_diagonal(C, 0.0)                      # món không tự giống chính nó
        keep = max(1, min(int(self.n_neighbors), n - 1))
        for j in range(n):                            # mỗi cột j: chỉ giữ keep món giống j nhất
            drop = np.argsort(-C[:, j])[keep:]
            C[drop, j] = 0.0
        self.C = C
        # độ phổ biến cho người dùng mới
        likes = data.ratings[data.ratings["rating"] >= 4].groupby("label").size()
        pop = likes.reindex(data.labels, fill_value=0).to_numpy(float)
        self.pop = pop / max(pop.max(), 1.0)
        # vector trọng số của từng người dùng cũ: (rating - 3) với món chấm >= 4
        self.user_w = {}
        for u, g in data.ratings.groupby("user_id"):
            w = np.zeros(n)
            for lab, r in zip(g["label"], g["rating"]):
                if r >= 4:
                    w[self.pos[lab]] = r - 3
            if w.any():
                self.user_w[u] = w

    def score(self, user_id, ctx=None):
        """30 điểm (vị trí i = dish_id i+1). Người dùng mới hoặc chưa thích món nào -> độ phổ biến."""
        w = self.user_w.get(user_id)
        if w is None:
            return self.pop.copy()
        return (w @ self.C) / w.sum()

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        s = self.score(query.user_id, query)
        return sorted(self.data.allowed(query), key=lambda lab: -s[self.pos[lab]])[:k]


class ModelAnh(Recommender):
    name = "M1 mở rộng: kNN ảnh + ngữ cảnh"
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
