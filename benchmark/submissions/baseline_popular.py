"""Baseline: món được nhiều người thích nhất (rating >= 4), ai cũng nhận cùng một danh sách."""
from interface import Recommender


class Model(Recommender):
    name = "Baseline phổ biến"
    author = "Nhóm trưởng"

    def fit(self, data):
        super().fit(data)
        likes = data.ratings[data.ratings["rating"] >= 4].groupby("label").size()
        self.order = likes.reindex(data.labels, fill_value=0).sort_values(ascending=False, kind="stable").index.tolist()

    def recommend(self, query, k=5):
        ok = set(self.data.allowed(query))
        return [lab for lab in self.order if lab in ok][:k]
