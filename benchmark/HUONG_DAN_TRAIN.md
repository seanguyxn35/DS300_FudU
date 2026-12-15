# Hướng dẫn chuẩn bị và train model gợi ý (dành cho thành viên)

Đọc `README.md` trước để nắm quy chế. File này hướng dẫn từng bước: từ cài môi trường đến lúc nộp bài.

```
1. Chuẩn bị môi trường  →  2. Hiểu dữ liệu  →  3. Viết model (1 file)  →  4. Thử tham số trên dev  →  5. Kiểm tra & nộp
```

*Model nhận diện ảnh (ConvNeXt-Tiny, EfficientNet-B0) đã được nhóm trưởng train xong và không thuộc gói này. Gói này chỉ dành cho các model gợi ý **M1–M6**.*

---

## 1. Chuẩn bị môi trường

### 1.1 Cài Python
- Cài **Python 3.11 trở lên** (khuyên dùng 3.12–3.14) từ https://www.python.org/downloads/. Khi cài, tick **"Add python.exe to PATH"**.
- Kiểm tra trong PowerShell: `py --version`.

### 1.2 Giải nén gói
Tạo thư mục `data-ag` rồi giải nén `goi_thanh_vien.zip` vào trong. Kết quả phải có cấu trúc:
```
data-ag\
├─ benchmark\        README.md, HUONG_DAN_TRAIN.md, interface.py, evaluate.py, requirements.txt,
│                    data\public\, submissions\
└─ recommend\        recommender.py, validate_dishes.py, nguyen_lieu.csv   (để chạy baseline M0)
```

### 1.3 Tạo môi trường ảo và cài thư viện
Mở PowerShell tại thư mục `data-ag`:
```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r benchmark\requirements.txt
```
- Không cần chạy `Activate.ps1`; gọi thẳng `.venv\Scripts\python.exe` để tránh lỗi ExecutionPolicy.
- Cài thêm khi model cần:
  - **M2:** `.venv\Scripts\python.exe -m pip install lightgbm`
  - **M4 dùng PyTorch:** `.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu` (bản CPU là đủ)
  - Nhớ **báo nhóm trưởng** để máy chấm cũng cài thư viện đó.

### 1.4 Kiểm tra môi trường
```powershell
cd benchmark
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe evaluate.py
```
Nếu thấy bảng có 3 baseline với điểm **0.424 (phổ biến), 0.396 (M0), 0.254 (ngẫu nhiên)** thì môi trường đã đúng.

### 1.5 Dùng VS Code và Jupyter (tùy chọn)
- Mở thư mục `data-ag` bằng VS Code, chọn interpreter `.venv\Scripts\python.exe`.
- Muốn dùng notebook thì cài `ipykernel`: `.venv\Scripts\python.exe -m pip install ipykernel`.
- **Đặt notebook trong `benchmark\`** để `from interface import ...` chạy được.

---

## 2. Hiểu dữ liệu

```python
from interface import load_bundle
data = load_bundle()

data.users.head()        # hồ sơ: vung, an_chay (bool), di_ung, ngan_sach
data.ratings.head()      # user_id, label, rating 1–5 (chỉ phần dùng để học)
data.scenarios.head()    # thoi_tiet, bua, ngan_sach, anchor_label -> chon (1–3 món)
data.dishes.loc["Pho"]   # metadata 1 món (mọi ô là chuỗi; đổi số bằng int(...))
data.dish_emb.shape      # (30, 512), thứ tự = data.labels
data.image_vector("Test/Pho/10.jpg")   # vector CLIP của 1 ảnh
```

Số liệu của bản giả lập hiện tại:

| | Số lượng |
|---|---|
| Người dùng | 150; người có lịch sử chấm trung bình 17 món (từ 5 đến 25) |
| Đánh giá dùng để học | 2,235 |
| Tình huống dùng để học | 300 |
| Truy vấn dev | 25 người dùng cũ, 9 người dùng mới, 148 tình huống |

**Bắt buộc nhớ:** model phải trả lời được **cả 3 nhóm truy vấn**, vì mỗi nhóm chiếm 1/3 điểm.
- **Người dùng mới** (`cold`): không có dòng nào trong `data.ratings`. CF hay MF thuần sẽ không có gì để dùng, cần **phương án dự phòng**: món phổ biến, hồ sơ người dùng hoặc metadata món.
- **Tình huống** (`scenario`): có `thoi_tiet`, `bua`, `ngan_sach` và có thể có `anchor_label` (món vừa chụp). Model bỏ qua ngữ cảnh sẽ mất điểm ở nhóm này.
- **Người dùng cũ** (`warm`): `query.exclude` chứa các món người đó đã chấm, không được gợi ý lại. `data.allowed(query)` đã tự bỏ các món này.

---

## 3. "Train" trong benchmark này nghĩa là gì

- **Toàn bộ việc học nằm trong `fit(data)`.** Mỗi lần chấm, máy nhóm trưởng gọi `fit()` lại từ đầu, nên **không nộp file weights**.
- `fit()` phải chạy xong trong **300 giây**; `recommend()` trung bình **≤ 200 ms** mỗi truy vấn.
- **Tham số chọn xong thì ghi làm giá trị mặc định trong `__init__`**, vì evaluator gọi `Model()` không truyền tham số:
  ```python
  class Model(Recommender):
      def __init__(self, n_factors=8, reg=0.1):   # giá trị đã chọn trên dev
          self.n_factors, self.reg = n_factors, reg
  ```
- **Seed cố định:** evaluator đã đặt seed 0 cho `random`, `numpy` và `torch`. Nếu tự tạo bộ sinh số ngẫu nhiên, dùng `np.random.default_rng(0)`.

---

## 4. Viết model và thử tham số trên dev

### 4.1 Tạo file
Copy `submissions\_template.py` thành `submissions\<ten>_<mx>.py`, ví dụ `an_m3.py`, rồi sửa `name`, `author`, `fit()`, `recommend()`.

### 4.2 Thử nhanh trong notebook hoặc script
Hàm `quick_eval` chấm trực tiếp, không phải chạy cả lượt chấm, nên tiện để dò tham số:
```python
from interface import load_bundle
from evaluate import quick_eval
from submissions.an_m3 import Model

data = load_bundle()                       # nạp 1 lần, dùng lại cho mọi lần thử
for shrink in [2, 5, 10, 20]:
    r = quick_eval(Model(shrink=shrink), data=data)
    print(shrink, round(r["score"], 3), round(r["ndcg_warm"], 3), round(r["ndcg_cold"], 3),
          round(r["ndcg_scenario"], 3), r["violation_rate"])
```
`r` còn chứa `ci95`, `precision`, `recall`, `hit`, `coverage`, `short_lists`, ...

### 4.3 Chấm đúng như máy chấm
Lệnh này chạy file trong tiến trình riêng và kiểm tra thời gian:
```powershell
..\.venv\Scripts\python.exe evaluate.py --only submissions\an_m3.py
```
Xem `results\leaderboard_dev.md`. Nếu bài lỗi thì mở `results\dev\an_m3.json` và xem mục `traceback`.

> ⚠️ **Đừng chạy theo từng 0.01 điểm trên dev.** Dev rất nhỏ (25 + 9 + 148 truy vấn), nên chênh lệch nằm trong CI 95% chỉ là nhiễu. Chọn tham số hợp lý, ổn định trên cả 3 nhóm, thay vì tham số cho điểm dev cao nhất.

---

## 5. Gợi ý cho từng model

### Đoạn code dùng chung (copy vào file của bạn nếu cần)
```python
import numpy as np
from interface import split_multi

def rating_matrix(data):
    """Ma trận người dùng × món (0 = chưa chấm), kèm bảng tra chỉ số."""
    users = list(data.users.index)
    upos = {u: i for i, u in enumerate(users)}
    pos = {lab: j for j, lab in enumerate(data.labels)}
    R = np.zeros((len(users), len(data.labels)))
    for u, lab, r in data.ratings[["user_id", "label", "rating"]].itertuples(index=False):
        R[upos[u], pos[lab]] = r
    return R, upos, pos

def popularity(data):
    """Độ phổ biến 0–1 theo số lượt thích (rating >= 4): phương án dự phòng cho người dùng mới."""
    likes = data.ratings[data.ratings["rating"] >= 4].groupby("label").size()
    p = likes.reindex(data.labels, fill_value=0).to_numpy(float)
    return p / p.max()

def context_match(d, q):
    """Mức khớp ngữ cảnh 0–1 của món d = data.dishes.loc[label] với truy vấn q."""
    tt, bua = split_multi(d["thoi_tiet"]), split_multi(d["bua_an"])
    s = 0.0
    if q.thoi_tiet:
        s += 1.0 if q.thoi_tiet in tt else (0.5 if "mọi thời tiết" in tt else 0.0)
    if q.bua:
        s += 1.0 if q.bua in bua else 0.0
    return s / 2

def minmax(x):
    """Đưa điểm về 0–1 trước khi cộng các thành phần khác thang đo."""
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)
```
Cách trả kết quả từ một mảng điểm `score` (30 phần tử, theo thứ tự `data.labels`):
```python
cand = self.data.allowed(query)
s = {lab: score[self.pos[lab]] for lab in cand}
return sorted(cand, key=s.get, reverse=True)[:k]
```

### M1: kNN trên embedding ảnh (content-based, dựa trên bộ nhớ)
- **Dữ liệu:** `data.dish_emb` (30 × 512), hoặc `data.image_emb` + `data.image_index` nếu muốn kNN ở mức từng ảnh; `data.image_vector(query.anchor_image)`.
- **Ý tưởng:**
  - Có ảnh vừa chụp: điểm món = cosine giữa vector ảnh đó và `dish_emb` (vector đã chuẩn hóa nên chỉ cần tích vô hướng).
  - Người dùng cũ: hồ sơ = trung bình `dish_emb` của các món họ chấm ≥ 4, có thể đặt trọng số theo (rating − 3). Điểm = cosine giữa hồ sơ và từng món.
  - Người dùng mới, không có ảnh: dùng `popularity()`.
- **Tham số nên thử:**
  - kNN ở mức món hay mức ảnh (top-k ảnh Train gần nhất, mỗi ảnh bỏ một phiếu cho món của nó);
  - số láng giềng k;
  - cách đặt trọng số khi tính hồ sơ.
- **Lưu ý:** "trông giống" không đồng nghĩa với "muốn ăn". Nên cộng thêm `context_match` cho nhóm tình huống.

### M2: LR / LightGBM theo người dùng (content-based, dựa trên model)
- **Dữ liệu:** mỗi dòng `data.ratings` thành một mẫu (người dùng, món); nhãn = `rating >= 4`.
- **Đặc trưng gợi ý:**
  - người dùng: vùng (one-hot), ăn chay, ngân sách;
  - món: vị và loại món (multi-hot), vùng, `gia_min_vnd`, `calo_kcal`;
  - **đặc trưng chéo:** món cùng vùng quê, giá / ngân sách, ...
- **Mở rộng cho ngữ cảnh:** thêm mẫu từ `data.scenarios`. Món được chọn là nhãn 1; các món hợp lệ còn lại trong tình huống đó là nhãn 0. Thêm đặc trưng `context_match`.
- **Dự đoán:** chấm xác suất "thích" cho từng món trong `allowed(query)`. Model dùng hồ sơ nên tự xử lý được người dùng mới.
- **Tham số nên thử:** `C` của LogisticRegression; `num_leaves`, `n_estimators`, `learning_rate` của LightGBM. Nhớ đặt `random_state=0` hoặc `seed=0`.

### M3: Item-based CF (dựa trên bộ nhớ)
- **Dữ liệu:** `rating_matrix(data)`.
- **Các bước:**
  1. Trừ trung bình của từng người dùng, chỉ trên các ô đã chấm.
  2. Tính độ giống giữa các món bằng cosine trên ma trận đã trừ trung bình (30 × 30).
  3. Điểm của món j cho người dùng u = tổng các (rating đã trừ trung bình của u với món i) × sim(i, j).
- **Có món vừa chụp:** cộng thêm `sim[anchor]`.
- **Người dùng mới:** không có dòng nào, nên dự phòng bằng `popularity()`.
- **Tham số nên thử:**
  - shrinkage, tức hệ số phạt cho các cặp món ít người cùng chấm;
  - chỉ giữ top-k láng giềng;
  - cosine hay Pearson.

### M4: Matrix Factorization (dựa trên model)
- **Dữ liệu:** `rating_matrix(data)`.
- **Cách làm:**
  - Đơn giản nhất: truncated SVD (`scipy.sparse.linalg.svds` hoặc `sklearn.decomposition.TruncatedSVD`) trên ma trận đã trừ trung bình.
  - Tốt hơn: ALS hoặc SGD chỉ trên các ô đã chấm, có regularization. Tự viết bằng numpy hay PyTorch đều được.
- **Người dùng mới:** chưa có vector người dùng, nên dự phòng bằng `popularity()` hoặc trung bình vector người dùng.
- **Có món vừa chụp:** dùng độ giống giữa các vector món.
- **Tham số nên thử:** số nhân tố (2–16; với 30 món thì không cần lớn), regularization, số vòng lặp. Đặt seed khi khởi tạo.

### M5: Context-aware
- **Dữ liệu:** `data.dishes` (`thoi_tiet`, `bua_an`, `gia_min_vnd`, `vung_mien`, ...) và `data.scenarios`.
- **Ý tưởng:**
  - Chấm theo luật: `context_match`, cộng ưu tiên món cùng vùng quê, cộng độ giống với món vừa chụp.
  - Hoặc **học trọng số** từ `data.scenarios`: món được chọn có thường khớp thời tiết hơn, khớp bữa hơn, rẻ hơn không? Có thể dùng LogisticRegression trên các đặc trưng khớp ngữ cảnh.
- **Không có ngữ cảnh** (người dùng cũ hoặc mới không kèm tình huống): dự phòng bằng `popularity()`.
- **Mốc cần vượt:** `m0_metadata.py` (M0 + M5 của hệ thống hiện tại) đạt 0.432 ở nhóm tình huống trên dev.

### M6: Hybrid
- **Ý tưởng:** kết hợp các thành phần, **mỗi thành phần đưa về thang 0–1 bằng `minmax`** rồi mới cộng.
- **Trọng số theo mức độ hiểu người dùng**, với n = số món người đó đã chấm:
  ```python
  n = self.n_ratings.get(query.user_id, 0)        # self.n_ratings = data.ratings.groupby("user_id").size()
  a = n / (n + shrink)                             # người mới: a = 0; người chấm nhiều: a gần 1
  score = a * minmax(so_thich) + (1 - a) * minmax(noi_dung_hoac_pho_bien) + w_ctx * ctx
  ```
  `so_thich` lấy từ CF hoặc MF; `noi_dung_hoac_pho_bien` lấy từ M1 hoặc `popularity()`; `ctx` là `context_match`.
- **Tham số nên thử:** `shrink`, `w_ctx`. Xem điểm **từng nhóm** để biết thành phần nào đang kéo điểm xuống.
- Có thể gom lại `fit()` của các thành viên khác (copy code vào file của bạn) **sau khi** họ đã nộp bản ổn định.

---

## 6. Checklist trước khi nộp

- [ ] Tên file `<ten>_<mx>.py`, không bắt đầu bằng `_`; có `class Model(Recommender)`; đã sửa `name` và `author`.
- [ ] Lệnh `evaluate.py --only submissions\<file>.py` chạy **không lỗi**.
- [ ] Cột **Vi phạm = 0%**, không có ghi chú "trả món bị loại trừ" hay "label sai".
- [ ] Không có (hoặc rất ít) ghi chú "thiếu món": luôn trả đủ 5 món khi `allowed()` có từ 5 món trở lên.
- [ ] Điểm **cao hơn cả 3 baseline**, và có điểm ở **cả 3 nhóm** (người dùng mới không bằng 0).
- [ ] `fit` dưới 300 giây, recommend dưới 200 ms mỗi truy vấn (xem cột *fit (s)* và *ms/truy vấn*).
- [ ] Không tự đọc file (`open`, `pd.read_csv`, ...), không truy cập mạng, không đọc `queries_*.csv`.
- [ ] Tham số đã chọn được ghi làm giá trị mặc định trong `__init__`.
- [ ] Chỉ dùng thư viện trong `requirements.txt`, hoặc đã báo nhóm trưởng cài thêm.
- [ ] Chạy 2 lần cho cùng một điểm (kết quả tái lập được).

## 7. Nộp bài

1. Gửi **đúng 1 file** `submissions\<ten>_<mx>.py` cho nhóm trưởng (Zalo / Drive).
2. Kèm 2–3 dòng ghi chú: ý tưởng chính, tham số đã chọn, điểm trên dev, thư viện cần cài thêm (nếu có).
3. Nhóm trưởng chấm trên **tập test ẩn** và gửi lại bảng xếp hạng. Không cần tự chấm test.
4. Khi có dữ liệu khảo sát thật, nhóm trưởng gửi gói mới. Bạn **giải nén đè `data\public\`**, chạy lại `evaluate.py` và chỉnh tham số nếu cần. Code không phải sửa.

## 8. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| `ModuleNotFoundError: interface` hoặc `submissions` | Chạy lệnh và notebook **trong thư mục `benchmark\`** |
| `UnicodeEncodeError` khi in tiếng Việt | Chạy `$env:PYTHONIOENCODING = "utf-8"` trước |
| `running scripts is disabled` khi activate venv | Không cần activate, gọi thẳng `..\.venv\Scripts\python.exe` |
| `KeyError` với `user_id` của người dùng mới | Người dùng mới không có trong `data.ratings`; dùng `.get(user_id, 0)` hoặc kiểm tra trước |
| `KeyError` khi tra `data.dishes.loc[...]` | Label phải đúng chính tả như `data.labels`, ví dụ `"Bun bo Hue"`, `"Banh mi"` |
| Điểm người dùng mới = 0 | Thiếu phương án dự phòng cho người chưa có lịch sử, xem mục 2 |
| Điểm thay đổi giữa các lần chạy | Chưa đặt seed cho bộ sinh số ngẫu nhiên hoặc model bạn tự tạo |
| `TypeError: ... class Model(Recommender)` | Class phải tên đúng là `Model` và kế thừa `Recommender` |
| `QUÁ GIỜ` | `fit` quá chậm: vector hóa bằng numpy thay vì vòng lặp Python, giảm số vòng lặp |
| Pandas cảnh báo `SettingWithCopy` / chained assignment | Dùng `df.loc[hàng, cột] = ...` thay cho `df[cột][hàng] = ...` (máy chấm dùng pandas 3) |
