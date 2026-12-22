"""M2 Logistic Regression - Chí Nhân.

Content-based theo README hiện tại của DS300_FudU:
- Metadata món từ data.dishes + embedding món data.dish_emb (PCA).
- Hồ sơ user từ data.users.
- Đặc trưng chéo user-món (vùng, ngân sách, ăn chay).
- Mỗi dòng data.ratings là một cặp (user, dish), nhãn = rating >= 4.
- score(user_id) trả về đúng 30 điểm theo thứ tự data.labels.

Chỉ dùng dữ liệu được truyền vào fit(data); không đọc file, không truy cập mạng.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from interface import DataBundle, Query, Recommender, split_multi


class Model(Recommender):
    name = "M2 Logistic Regression content-based"
    author = "Chí Nhân"

    def __init__(self, C: float = 0.1, n_components: int = 12):
        # Giá trị mặc định sẽ được cập nhật sau khi tuning bằng dev.
        self.C = float(C)
        self.n_components = int(n_components)
        self.random_state = 0

    @staticmethod
    def _text(value, default=""):
        if value is None:
            return default
        return str(value).strip()

    @staticmethod
    def _number(value, default=0.0):
        try:
            number = float(value)
            return number if np.isfinite(number) else float(default)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _is_vegetarian(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        return str(value).strip().lower() in {"có", "co", "true", "1", "yes"}

    def _user(self, user_id):
        if user_id in self.data.users.index:
            row = self.data.users.loc[user_id]
            if hasattr(row, "iloc") and not hasattr(row, "get"):
                row = row.iloc[0]
            return row
        # Fallback nếu một user_id không có trong bảng hồ sơ.
        return {
            "vung": "không rõ",
            "an_chay": False,
            "di_ung": "không",
            "ngan_sach": 0,
        }

    def _features(self, user_id, label):
        user = self._user(user_id)
        dish = self.data.dishes.loc[label]
        f = {}

        # Hồ sơ người dùng.
        user_region = self._text(user.get("vung", "không rõ"), "không rõ")
        if user_region and user_region.lower() not in {"không rõ", "nan", "none"}:
            f[f"user_region={user_region}"] = 1.0

        vegetarian = self._is_vegetarian(user.get("an_chay", False))
        f["user_vegetarian"] = float(vegetarian)
        for token in split_multi(user.get("di_ung", "")):
            f[f"user_allergy={token}"] = 1.0

        budget = self._number(user.get("ngan_sach", 0))
        f["user_budget_10000vnd"] = budget / 10000.0

        # Metadata phân loại của món.
        for col in ("vung_mien", "tinh_thanh_goc", "loai_mon", "an_nong_nguoi"):
            value = self._text(dish.get(col, ""))
            if value and value.lower() not in {"nan", "none", "không rõ"}:
                f[f"dish_{col}={value}"] = 1.0

        # Metadata nhiều giá trị: vị, nguyên liệu chính, thời tiết và bữa.
        for col in ("vi_chinh", "nguyen_lieu_chinh", "thoi_tiet", "bua_an", "di_ung"):
            for token in split_multi(dish.get(col, "")):
                f[f"dish_{col}={token}"] = 1.0

        price_min = self._number(dish.get("gia_min_vnd", 0))
        price_max = self._number(dish.get("gia_max_vnd", price_min), price_min)
        calories = self._number(dish.get("calo_kcal", 0))
        f["dish_price_min_10000vnd"] = price_min / 10000.0
        f["dish_price_max_10000vnd"] = price_max / 10000.0
        f["dish_calories_100kcal"] = calories / 100.0

        dish_vegetarian = self._text(dish.get("an_chay", "")).lower()
        has_vegetarian_version = "có phiên bản chay" in dish_vegetarian
        f["dish_has_vegetarian_version"] = float(has_vegetarian_version)
        f["dish_is_not_vegetarian"] = float(dish_vegetarian == "không")

        # Đặc trưng chéo user - món theo hướng dẫn M2.
        f["cross_same_region"] = float(
            bool(user_region) and user_region == self._text(dish.get("vung_mien", ""))
        )
        f["cross_price_budget_ratio"] = (
            ((price_min + price_max) / 2.0) / max(budget, 1.0)
        )
        f["cross_fits_budget"] = float(budget > 0 and price_min <= budget)
        f["cross_vegetarian_x_vegetarian_dish"] = float(
            vegetarian and has_vegetarian_version
        )

        user_allergies = set(split_multi(user.get("di_ung", "")))
        dish_allergies = set(split_multi(dish.get("di_ung", "")))
        f["cross_allergy_overlap"] = float(bool(user_allergies & dish_allergies))

        # PCA components của embedding món (30 x 512 -> n_components).
        if self.embedding_features is not None:
            for i, value in enumerate(self.embedding_features[self.pos[label]]):
                f[f"dish_embedding_pc_{i}"] = float(value)

        return f

    def fit(self, data: DataBundle) -> None:
        super().fit(data)
        self.pos = {label: i for i, label in enumerate(data.labels)}

        # PCA chỉ học trên dish_emb được cấp trong DataBundle.
        embeddings = np.asarray(data.dish_emb, dtype=np.float64)
        n_components = min(self.n_components, embeddings.shape[0] - 1, embeddings.shape[1])
        self.pca = PCA(
            n_components=n_components,
            svd_solver="full",
            random_state=self.random_state,
        )
        self.embedding_features = self.pca.fit_transform(embeddings)

        # Mỗi rating là một mẫu user-dish; nhãn thích = rating >= 4.
        ratings = data.ratings[["user_id", "label", "rating"]]
        feature_rows = []
        targets = []
        for user_id, label, rating in ratings.itertuples(index=False, name=None):
            if label not in self.pos:
                continue
            feature_rows.append(self._features(user_id, label))
            targets.append(int(int(rating) >= 4))

        # Phương án dự phòng cho trường hợp không có đủ hai lớp.
        liked_counts = ratings[ratings["rating"].astype(int) >= 4].groupby("label").size()
        self.popularity = liked_counts.reindex(data.labels, fill_value=0).to_numpy(float)
        if self.popularity.max() > 0:
            self.popularity /= self.popularity.max()

        self.vectorizer = DictVectorizer(sparse=True, sort=True)
        X = self.vectorizer.fit_transform(feature_rows)
        self.scaler = StandardScaler(with_mean=False)
        X = self.scaler.fit_transform(X)

        y = np.asarray(targets, dtype=np.int8)
        if len(np.unique(y)) < 2:
            self.classifier = None
            return

        self.classifier = LogisticRegression(
            C=self.C,
            max_iter=1000,
            solver="liblinear",
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.classifier.fit(X, y)

    def score(self, user_id, ctx=None):
        """Trả mảng 30 điểm, vị trí i ứng với data.labels[i].

        User mới vẫn có hồ sơ trong data.users; nếu model không thể fit thì dùng popularity.
        ctx được nhận để tương thích interface chung; M2 cơ bản không học context.
        """
        rows = [self._features(user_id, label) for label in self.data.labels]
        X = self.scaler.transform(self.vectorizer.transform(rows))
        if self.classifier is None:
            return self.popularity.copy()
        scores = self.classifier.predict_proba(X)[:, 1]
        if not np.isfinite(scores).all():
            return self.popularity.copy()
        return np.asarray(scores, dtype=float)

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        scores = self.score(query.user_id, query)
        candidates = self.data.allowed(query)
        return sorted(
            candidates,
            key=lambda label: (-float(scores[self.pos[label]]), self.pos[label]),
        )[:max(0, int(k))]
