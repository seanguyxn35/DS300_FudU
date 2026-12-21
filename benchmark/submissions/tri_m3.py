r"""M3 Item-based Collaborative Filtering, tương đồng Pearson - Trí

Ý tưởng: hai món giống nhau nếu cùng một người thường chấm cả hai cao hơn (hoặc thấp hơn) mức trung bình của món.
Điểm món i của người dùng u = TB(i) + sum_j sim(i,j) * (r_uj - TB(j)) / sum_j sim(i,j),
với j là tối đa k món giống i nhất mà u đã chấm (chỉ lấy sim > 0).

Pearson giữa 2 món tính trên những người đã chấm cả hai; ít hơn min_common người thì sim = 0.
shrink > 0 kéo sim về 0 khi ít người chấm chung: sim * n / (n + shrink).
Người dùng mới, hoặc món không có láng giềng nào: điểm = TB(i).
Thư viện: numpy. Không đọc file, không truy cập mạng.
"""
import numpy as np

from interface import DataBundle, Query, Recommender


class Model(Recommender):
    name = "M3 Item-based CF (Pearson)"
    author = "Trí"

    # Chọn trên dev (results/tri_m3/tuning_dev.csv): NDCG@5 đi ngang với k >= 5, shrink không cải thiện
    # nên để 0; mọi cặp món có >= 23 người chấm chung nên min_common=5 chưa lọc cặp nào.
    def __init__(self, k=10, shrink=0, min_common=5):
        self.k, self.shrink, self.min_common = k, shrink, min_common

    def fit(self, data: DataBundle) -> None:
        super().fit(data)
        # ma trận người dùng × món, ô chưa chấm là NaN; cột theo data.labels (= dish_id 1..30)
        R = data.ratings.pivot_table(index="user_id", columns="label", values="rating").reindex(columns=data.labels)
        X = R.to_numpy(float)
        rated = ~np.isnan(X)
        self.users = {u: i for i, u in enumerate(R.index)}
        self.X = X

        # trung bình từng món; món chưa ai chấm thì lấy trung bình chung
        count = rated.sum(axis=0)
        total = np.where(rated, X, 0.0).sum(axis=0)
        self.item_mean = np.where(count > 0, total / np.maximum(count, 1), total.sum() / count.sum())

        # Pearson theo từng cặp món; NaN (quá ít người chấm chung hoặc phương sai 0) -> 0
        sim = np.nan_to_num(R.corr(method="pearson", min_periods=max(2, int(self.min_common))).to_numpy(float))
        np.fill_diagonal(sim, 0.0)
        if self.shrink:
            common = rated.T.astype(float) @ rated.astype(float)  # số người chấm chung
            sim = sim * common / (common + self.shrink)
        self.sim = sim

    def score(self, user_id, ctx=None):
        """30 điểm (dự đoán số sao), vị trí i ứng với dish_id i+1."""
        out = self.item_mean.copy()
        u = self.users.get(user_id)
        if u is None:  # người dùng mới
            return out
        mine = np.flatnonzero(~np.isnan(self.X[u]))
        dev = self.X[u, mine] - self.item_mean[mine]
        for i in range(len(out)):
            s = self.sim[i, mine]
            top = np.argsort(-s, kind="stable")[:self.k]
            top = top[s[top] > 0]
            if len(top):
                out[i] += s[top] @ dev[top] / s[top].sum()
        return out

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        s = self.score(query.user_id, query)
        idx = {lab: i for i, lab in enumerate(self.data.labels)}
        return sorted(self.data.allowed(query), key=lambda lab: -s[idx[lab]])[:k]
