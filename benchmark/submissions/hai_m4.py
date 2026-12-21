r"""M4 Matrix Factorization (ALS có bias) - Hải

rating ~ mu + b_user + b_món + p_user . q_món, học bằng ALS (ridge) trên các ô đã chấm.
f = số vector ẩn, lam = hệ số regularization. User chưa có lịch sử: p = 0, b_user = 0, điểm = mu + b_món.
"""
import numpy as np

from interface import DataBundle, Query, Recommender


class Model(Recommender):
    name = "M4 Matrix Factorization (ALS)"
    author = "Hải"

    def __init__(self, f=10, lam=5.0, iters=20, seed=0):
        self.f, self.lam, self.iters, self.seed = f, lam, iters, seed

    def fit(self, data: DataBundle) -> None:
        super().fit(data)
        assert list(data.dishes["dish_id"].astype(int)) == list(range(1, 31)), "labels phải theo dish_id 1..30"
        R = data.ratings.pivot_table(index="user_id", columns="label", values="rating", aggfunc="mean").reindex(columns=data.labels)
        self.users = {u: i for i, u in enumerate(R.index)}
        X = R.to_numpy()
        M = ~np.isnan(X)
        self.mu = X[M].mean()
        nu, ni, f = X.shape[0], X.shape[1], self.f
        rng = np.random.default_rng(self.seed)
        # cột cuối của U là b_user, của V là b_món
        U = np.hstack([rng.normal(0, 0.1, (nu, f)), np.zeros((nu, 1))])
        V = np.hstack([rng.normal(0, 0.1, (ni, f)), np.zeros((ni, 1))])
        I = np.eye(f + 1)
        for _ in range(self.iters):
            for u in range(nu):
                m = M[u]
                A = np.hstack([V[m, :f], np.ones((m.sum(), 1))])
                U[u] = np.linalg.solve(A.T @ A + self.lam * I, A.T @ (X[u, m] - self.mu - V[m, f]))
            for i in range(ni):
                m = M[:, i]
                A = np.hstack([U[m, :f], np.ones((m.sum(), 1))])
                V[i] = np.linalg.solve(A.T @ A + self.lam * I, A.T @ (X[m, i] - self.mu - U[m, f]))
        self.U, self.V = U, V

    def score(self, user_id, ctx=None):
        """30 điểm (dự đoán số sao), vị trí i ứng với dish_id i+1."""
        f = self.f
        if user_id not in self.users:  # user mới: chỉ có bias món
            return self.mu + self.V[:, f]
        u = self.U[self.users[user_id]]
        return self.mu + u[f] + self.V[:, f] + self.V[:, :f] @ u[:f]

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        s = self.score(query.user_id, query)
        idx = {lab: i for i, lab in enumerate(self.data.labels)}
        return sorted(self.data.allowed(query), key=lambda lab: -s[idx[lab]])[:k]
