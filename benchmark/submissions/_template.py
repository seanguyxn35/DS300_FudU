r"""<Mx Tên model> - <Tên thành viên>

1. Copy file này thành submissions/<ten>_<mx>.py, ví dụ an_m3.py (file bắt đầu bằng "_" sẽ không được chấm).
2. Sửa name, author, fit(), recommend(). Chỉ nộp đúng 1 file này.
3. Tự chấm trên dev:   ..\.venv\Scripts\python.exe evaluate.py --only submissions\an_m3.py
"""
import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from interface import DataBundle, Query, Recommender, split_multi  # noqa: F401


class Model(Recommender):
    name = "Mx Tên model"
    author = "Tên bạn"

    def fit(self, data: DataBundle) -> None:
        super().fit(data)  # giữ dòng này: lưu data vào self.data
        # Học ở đây. Dữ liệu gợi ý cho từng model:
        #   M1 kNN embedding ảnh   : data.dish_emb (30×512, thứ tự = data.labels), data.image_emb + data.image_index,
        #                            data.image_vector(query.anchor_image)
        #   M2 LR / LightGBM        : hồ sơ data.users × đặc trưng data.dishes -> nhãn từ data.ratings (rating >= 4)
        #   M3 Item-based CF        : ma trận người dùng × món từ data.ratings
        #   M4 Matrix Factorization : như M3
        #   M5 Context-aware        : data.dishes (thoi_tiet, bua_an, gia_min_vnd, ...) + data.scenarios
        #                            (người dùng chọn món gì trong ngữ cảnh nào)
        #   M6 Hybrid               : kết hợp các ý trên; số đánh giá của người dùng = mức độ "hiểu" người dùng
        self.n_ratings = data.ratings.groupby("user_id").size()

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        # Đã bỏ sẵn món vi phạm chay / dị ứng / ngân sách và món trong query.exclude
        candidates = self.data.allowed(query)
        scores = {lab: 0.0 for lab in candidates}  # TODO: chấm điểm từng món
        return sorted(candidates, key=lambda lab: -scores[lab])[:k]
