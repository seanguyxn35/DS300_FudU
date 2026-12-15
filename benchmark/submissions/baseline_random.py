"""Baseline: chọn ngẫu nhiên trong các món hợp lệ. Model nào cũng phải vượt mốc này."""
import zlib

import numpy as np

from interface import Recommender


class Model(Recommender):
    name = "Baseline ngẫu nhiên"
    author = "Nhóm trưởng"

    def recommend(self, query, k=5):
        candidates = self.data.allowed(query)
        rng = np.random.default_rng(zlib.crc32(query.query_id.encode()))  # cố định theo truy vấn
        return list(rng.permutation(candidates)[:k])
