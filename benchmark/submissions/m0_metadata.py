"""M0 + M5: recommender hiện tại của hệ thống (recommend/recommender.py), bọc theo interface chung.

Độ giống món theo metadata + ngữ cảnh (thời tiết, bữa, vùng quê của người dùng). Không dùng lịch sử đánh giá,
nên không cá nhân hóa được cho truy vấn không có món vừa chụp và ngữ cảnh.
"""
import sys
from pathlib import Path

from interface import Recommender, split_multi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "recommend"))
from recommender import Context  # noqa: E402
from recommender import Recommender as MetadataRecommender  # noqa: E402


class Model(Recommender):
    name = "M0+M5 Metadata + ngữ cảnh (hệ thống hiện tại)"
    author = "Nhóm trưởng"

    def fit(self, data):
        super().fit(data)
        ingredients = {r["nguyen_lieu"]: (r["nhom"], set(split_multi(r["di_ung"])))
                       for r in data.ingredients.to_dict("records")}
        self.rec = MetadataRecommender(data.dishes.reset_index(drop=True), ingredients)

    def recommend(self, query, k=5):
        ctx = Context(thoi_tiet=query.thoi_tiet, bua=query.bua, vung=self.data.users.loc[query.user_id, "vung"],
                      ngan_sach=query.ngan_sach, an_chay=query.an_chay, di_ung=list(query.di_ung))
        recognized = [(query.anchor_label, 1.0)] if query.anchor_label else []
        out = self.rec.recommend(recognized, ctx, k=len(self.data.labels))
        return [r["label"] for r in out if r["label"] not in query.exclude][:k]
