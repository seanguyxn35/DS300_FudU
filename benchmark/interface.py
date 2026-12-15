"""Interface chung cho mọi model gợi ý món (M0–M6).

Thành viên chỉ nộp 1 file .py trong submissions/, có class `Model(Recommender)`.
Model chỉ được dùng dữ liệu nhận qua `fit(data)`, không tự đọc file khác (xem README.md).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parent
PUBLIC = BENCH / "data" / "public"
PRIVATE = BENCH / "data" / "private"
SEP = ";"
K = 5  # số món gợi ý được chấm


def split_multi(value):
    """'cay;đậm đà' -> ['cay', 'đậm đà']; bỏ ô trống và giá trị 'không'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [v.strip() for v in str(value).split(SEP) if v.strip() and v.strip() != "không"]


@dataclass(frozen=True)
class Query:
    """Một lần người dùng xin gợi ý. Trường nào không có thì là None / rỗng."""
    query_id: str
    user_id: str
    thoi_tiet: str | None = None      # nóng / lạnh / mưa
    bua: str | None = None            # sáng / trưa / tối / ăn vặt
    ngan_sach: int | None = None      # VND cho 1 phần
    anchor_label: str | None = None   # món vừa nhận diện từ ảnh
    anchor_image: str | None = None   # ảnh đó; lấy vector bằng data.image_vector(anchor_image)
    an_chay: bool = False             # ràng buộc cứng
    di_ung: frozenset = frozenset()   # ràng buộc cứng, vd {"hải sản"}
    exclude: frozenset = frozenset()  # món không được gợi ý (đã có trong lịch sử, hoặc chính anchor)


@dataclass
class DataBundle:
    """Toàn bộ dữ liệu model được phép dùng."""
    labels: list[str]            # 30 món, thứ tự cố định (dùng cho dish_emb)
    dishes: pd.DataFrame         # dishes.csv, index = label, mọi ô là chuỗi
    ingredients: pd.DataFrame    # nguyen_lieu.csv: nguyen_lieu, nhom, di_ung
    users: pd.DataFrame          # index = user_id: vung, an_chay (bool), di_ung, ngan_sach
    ratings: pd.DataFrame        # user_id, label, rating (1–5): lịch sử đánh giá dùng để học
    scenarios: pd.DataFrame      # câu trả lời tình huống dùng để học: user_id, thoi_tiet, bua, ngan_sach, anchor_label, chon
    image_index: pd.DataFrame    # path, split, label: ứng với từng dòng image_emb
    image_emb: np.ndarray        # (N, 512) float32, CLIP ViT-B/32, đã chuẩn hóa L2
    dish_emb: np.ndarray         # (30, 512) float32: trung bình embedding ảnh Train mỗi món, chuẩn hóa L2
    info: dict = field(default_factory=dict)  # VERSION.json: nguồn dữ liệu (giả lập / khảo sát), ngày dựng
    _img_pos: dict = field(default_factory=dict, repr=False)

    def image_vector(self, path):
        """Vector CLIP của 1 ảnh trong image_index (None nếu không có)."""
        if not self._img_pos:
            self._img_pos.update({p: i for i, p in enumerate(self.image_index["path"])})
        i = self._img_pos.get(path)
        return None if i is None else self.image_emb[i]

    def violates(self, label, query):
        """True nếu món vi phạm ràng buộc cứng của truy vấn (chay, dị ứng, ngân sách)."""
        d = self.dishes.loc[label]
        if query.an_chay and d["an_chay"] == "không":
            return True
        if query.di_ung & set(split_multi(d["di_ung"])):
            return True
        return query.ngan_sach is not None and int(d["gia_min_vnd"]) > query.ngan_sach

    def allowed(self, query):
        """Các món được phép gợi ý cho truy vấn: không vi phạm và không nằm trong exclude."""
        return [lab for lab in self.labels if lab not in query.exclude and not self.violates(lab, query)]


class Recommender(ABC):
    """Lớp cha của mọi model. Đặt name/author, cài fit() và recommend()."""
    name = "Chưa đặt tên"     # vd "M3 Item-based CF"
    author = "Chưa đặt tên"   # tên thành viên

    def fit(self, data: DataBundle) -> None:
        """Học từ dữ liệu. Gọi 1 lần trước mọi recommend()."""
        self.data = data

    @abstractmethod
    def recommend(self, query: Query, k: int = K) -> list[str]:
        """Trả về tối đa k label món, xếp từ nên gợi ý nhất. Không trả món trong query.exclude."""


# ---------- đọc dữ liệu (evaluate.py dùng; thành viên không cần gọi) ----------

def _read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def load_bundle(public_dir=PUBLIC):
    import json
    public_dir = Path(public_dir)
    labels = (public_dir / "labels.txt").read_text(encoding="utf-8").splitlines()
    dishes = _read_csv(public_dir / "dishes.csv").set_index("label", drop=False).loc[labels]
    users = _read_csv(public_dir / "users.csv").set_index("user_id", drop=False)
    users["an_chay"] = users["an_chay"] == "có"
    ratings = _read_csv(public_dir / "ratings_train.csv")
    ratings["rating"] = ratings["rating"].astype(int)
    return DataBundle(
        labels=labels, dishes=dishes, ingredients=_read_csv(public_dir / "nguyen_lieu.csv"), users=users,
        ratings=ratings, scenarios=_read_csv(public_dir / "scenarios_train.csv"),
        image_index=_read_csv(public_dir / "image_index.csv"),
        image_emb=np.load(public_dir / "image_emb.npy").astype(np.float32),
        dish_emb=np.load(public_dir / "dish_emb.npy").astype(np.float32),
        info=json.loads((public_dir / "VERSION.json").read_text(encoding="utf-8")))


def load_queries(path):
    """-> list[(Query, {label: gain}, group)]. Đáp án chỉ evaluate.py dùng."""
    out = []
    for r in _read_csv(path).to_dict("records"):
        q = Query(query_id=r["query_id"], user_id=r["user_id"], thoi_tiet=r["thoi_tiet"] or None,
                  bua=r["bua"] or None, ngan_sach=int(r["ngan_sach"]) if r["ngan_sach"] else None,
                  anchor_label=r["anchor_label"] or None, anchor_image=r["anchor_image"] or None,
                  an_chay=r["an_chay"] == "có", di_ung=frozenset(split_multi(r["di_ung"])),
                  exclude=frozenset(split_multi(r["exclude"])))
        gains = {lab: float(g) for lab, g in (x.split(":") for x in split_multi(r["relevant"]))}
        out.append((q, gains, r["group"]))
    return out
