r"""<Mx Tên model> - <Tên thành viên>

1. Copy file này thành submissions/<ten>_<mx>.py, ví dụ tri_m3.py (file bắt đầu bằng "_" sẽ không được chấm).
2. Sửa name, author, __init__ (tham số), fit(), score(). Chỉ nộp đúng 1 file này.
3. Thử tham số + xuất bảng điểm + chỉ số (xem HUONG_DAN_TRAIN.md mục 4):
     ..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py --grid k=3,5,10
     ..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py
"""
import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from interface import DataBundle, Query, Recommender, split_multi  # noqa: F401


class Model(Recommender):
    name = "Mx Tên model"
    author = "Tên bạn"

    def __init__(self):  # tham số chọn xong thì ghi làm giá trị mặc định ở đây, ví dụ def __init__(self, k=10)
        pass

    def fit(self, data: DataBundle) -> None:
        super().fit(data)  # giữ dòng này: lưu data vào self.data
        # Thứ tự 30 món = data.labels = dish_id 1..30 (dishes.csv có cột dish_id).
        # Học ở đây, chỉ từ data (đừng tự đọc file). Dữ liệu gợi ý cho từng model:
        #   M1 cosine dish_emb      : data.dish_emb (30×512) -> ma trận cosine 30×30; món user thích = rating >= 4
        #   M2 Logistic Regression  : data.dishes + data.dish_emb + data.users -> nhãn từ data.ratings (rating >= 4)
        #   M3 Item-based CF        : ma trận user×món từ data.ratings, tương đồng Pearson giữa các món, số láng giềng k
        #   M4 Matrix Factorization : SVD hoặc ALS trên cùng ma trận; thử số vector ẩn 5, 10, 20
        #   M5 Context-aware        : data.dishes (thoi_tiet, bua_an, gia_min_vnd, ...) + data.scenarios
        #   M6 Hybrid               : nhóm trưởng làm sau, từ file mX_scores.csv của các phương pháp
        self.n_ratings = data.ratings.groupby("user_id").size()

    def score(self, user_id, ctx=None):
        """Trả mảng numpy 30 điểm (điểm càng cao càng nên gợi ý); vị trí i ứng với dish_id i+1.

        Phải trả được cho MỌI user_id trong data.users, kể cả người dùng mới (chưa có dòng nào trong data.ratings):
        dùng phương án dự phòng như độ phổ biến. Không cần tự loại món đã chấm hay món vi phạm: recommend() lo việc đó.
        ctx (tùy chọn): Query của tình huống nếu model có dùng ngữ cảnh.
        """
        return np.zeros(len(self.data.labels))  # TODO

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        # Giữ nguyên: lấy top-k từ score(), chỉ trong các món được phép (đã bỏ món vi phạm + món trong query.exclude)
        s = self.score(query.user_id, query)
        idx = {lab: i for i, lab in enumerate(self.data.labels)}
        return sorted(self.data.allowed(query), key=lambda lab: -s[idx[lab]])[:k]
