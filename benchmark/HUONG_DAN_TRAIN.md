# Hướng dẫn chuẩn bị và train model gợi ý (dành cho thành viên)

Đọc `README.md` trước để nắm quy chế. File này hướng dẫn từng bước: từ cài môi trường đến lúc nộp bài.

```
1. Chuẩn bị môi trường  →  2. Hiểu dữ liệu  →  3. Viết model (1 file)  →  4. Thử tham số, xuất bảng điểm + chỉ số  →  5. Viết mô tả, kiểm tra & nộp
```

*Model nhận diện ảnh (ConvNeXt-Tiny, EfficientNet-B0) đã được nhóm trưởng train xong và không thuộc gói này. Gói này chỉ dành cho các model gợi ý **M1–M6**.*

---

## 0. Phân công và sản phẩm cần nộp

| Phương pháp | Người thực hiện | Ghi chú |
|---|---|---|
| **M1** cosine trên `dish_emb` | Thành Nhân | Đã nộp bản đầu theo interface cũ; cần bổ sung `score()`, bảng điểm, chỉ số và đoạn mô tả theo mục dưới |
| **M2** Logistic Regression | Chí Nhân | |
| **M3** Item-based CF (Pearson) | Trsi | |
| **M4** Matrix Factorization (SVD hoặc ALS) | Trsi | |
| **M5** Context-aware | Chí Nhân | Làm sau M2; nộp đủ 4 sản phẩm như M1–M4 |
| **M6** Hybrid | Nhóm trưởng | Làm sau, từ các file `outputs\mX_scores.csv` |

**Mỗi phương pháp nộp 4 thứ** (gửi nhóm trưởng qua Zalo/Drive):
1. **File code** `submissions\<ten>_<mx>.py`: học từ dữ liệu train (`fit`) và trả điểm cho đủ 30 món của một người dùng (`score`). Dùng chung `dish_id` 1–30 (thứ tự `data.labels`) và bộ dữ liệu đã chia sẵn, **không tự chia lại**.
2. **Bảng điểm dự đoán** `outputs\<file>_scores.csv`: mỗi dòng một người dùng, 30 cột điểm. **Sinh tự động** bằng `chay_phuong_phap.py` (mục 4.3), không làm tay.
3. **Chỉ số** `results\<file>\metrics_dev.csv`: Precision@5, NDCG@5, Hit@5 trên tập dev chung. Cũng sinh tự động.
4. **Đoạn mô tả** khoảng nửa trang cho chương Methods, theo mẫu `MAU_MO_TA.md`. M4 kèm bảng thử số vector ẩn (5, 10, 20) từ `results\<file>\tuning_dev.csv`.

Quy tắc chung: chỉ huấn luyện trên dữ liệu nhận qua `fit(data)` (`ratings_train`, `scenarios_train`, ...); không đọc `queries_*.csv` hay `data\private`; chỉ sửa file của mình; muốn đổi `interface.py`, `evaluate.py`, `chay_phuong_phap.py` thì báo nhóm trưởng.

---

## 1. Chuẩn bị môi trường

### 1.1 Cài Python
- Cài **Python 3.11 trở lên** (khuyên dùng 3.12–3.14) từ https://www.python.org/downloads/. Khi cài, tick **"Add python.exe to PATH"**.
- Kiểm tra trong PowerShell: `py --version`.

### 1.2 Giải nén gói
Tạo thư mục `data-ag` rồi giải nén `goi_thanh_vien.zip` vào trong. Kết quả phải có cấu trúc:
```
data-ag\
├─ benchmark\        README.md, HUONG_DAN_TRAIN.md, MAU_MO_TA.md, interface.py, evaluate.py, chay_phuong_phap.py, requirements.txt,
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
Nếu thấy bảng có 3 baseline với điểm **0.656 (phổ biến), 0.402 (M0), 0.360 (ngẫu nhiên)** thì môi trường đã đúng.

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

Số liệu của bản khảo sát hiện tại (Google Form, 45 người sau khi loại 6 người chấm mọi món cùng 1 điểm):

| | Số lượng |
|---|---|
| Người dùng | 45; 40 người có lịch sử, trung bình 25 món (từ 19 đến 30) |
| Đánh giá dùng để học | 1.002 (điểm 1–5: 4% / 11% / 31% / 28% / 26%) |
| Tình huống dùng để học | 88 |
| Truy vấn dev | 9 người dùng cũ, 2 người dùng mới, 40 tình huống |

**Bắt buộc nhớ:** model phải trả lời được **cả 3 nhóm truy vấn**. Mỗi nhóm chiếm 1/3 điểm. Nhóm người dùng mới ở dev chỉ có 2 truy vấn nên điểm nhóm này rất nhiễu.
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

### 4.3 Thử tham số, xuất bảng điểm và chỉ số (công cụ chính)
`chay_phuong_phap.py` làm 3 việc cho file của bạn. Model cần có `score(user_id)` (mẫu trong `_template.py`).
```powershell
cd benchmark
$env:PYTHONIOENCODING = "utf-8"
# a) bảng thử tham số: mỗi --grid là 1 tham số của __init__, nhiều --grid thì thử mọi tổ hợp
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py --grid k=3,5,10,20
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m4.py --grid f=5,10,20 --grid lam=2,5,10
# b) sau khi ghi tham số đã chọn làm mặc định trong __init__: xuất sản phẩm chính thức
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py
```
- (a) ghi `results\<file>\tuning_dev.csv`: bảng so sánh tham số, dùng cho đoạn mô tả.
- (b) ghi `outputs\<file>_scores.csv` (bảng điểm 45 người dùng × 30 món) và `results\<file>\metrics_dev.csv` (NDCG@5, P@5, Hit@5, chung và theo từng nhóm truy vấn). Script báo lỗi nếu `score()` trả sai kích thước hoặc có NaN (thường do chưa có phương án dự phòng cho người dùng mới).

### 4.4 Chấm đúng như máy chấm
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

### M1: cosine trên embedding món (content-based, dựa trên bộ nhớ)
- **Dữ liệu:** `data.dish_emb` (30 × 512, đã chuẩn hóa, thứ tự = `data.labels`) và `data.ratings`.
- **Cách làm:** tính **ma trận cosine 30 × 30** giữa các món (`dish_emb @ dish_emb.T`). Người dùng cũ: lấy các món họ thích (rating ≥ 4, có thể đặt trọng số theo rating − 3), điểm của một món = độ giống với các món thích đó (có thể chỉ giữ vài món gần nhất của mỗi món thích). Người dùng mới: `popularity()`.
- **Tham số nên thử:** số món gần nhất giữ lại, có trừ vector trung bình trước khi tính cosine hay không, cách đặt trọng số.
- **Lưu ý:** "trông giống" không đồng nghĩa với "muốn ăn". Nếu kết quả không vượt baseline phổ biến thì ghi đúng như vậy trong báo cáo. Có thể thêm `data.image_vector(query.anchor_image)` cho nhóm tình huống (ảnh vừa chụp), nhưng phần cơ bản là cosine 30 × 30.

### M2: Logistic Regression "người dùng có thích món" (content-based, dựa trên model)
- **Dữ liệu:** bảng đặc trưng món từ `data.dishes` (loại món, vị, vùng, `gia_min_vnd`, `calo_kcal`, ...) **cộng embedding** (`dish_emb`, nên giảm chiều bằng PCA/SVD xuống vài thành phần vì chỉ có 30 món); hồ sơ người dùng từ `data.users`.
- **Nhãn:** mỗi dòng `data.ratings` là một mẫu (người dùng, món); nhãn = `rating >= 4` (thích).
- **Đặc trưng chéo nên có:** món cùng vùng với người dùng, giá so với ngân sách, ăn chay × món có bản chay.
- **Dự đoán:** xác suất "thích" cho cả 30 món. Model dùng hồ sơ nên tự tính được cho người dùng mới.
- **Tham số nên thử:** `C` của `LogisticRegression` (0.01 đến 10), số thành phần PCA. Đặt `random_state=0`. Chuẩn hóa đặc trưng (`StandardScaler`) trước khi fit.
- **Mở rộng (tùy chọn):** thêm mẫu từ `data.scenarios` cho nhóm tình huống.

### M3: Item-based CF, tương đồng Pearson (dựa trên bộ nhớ)
- **Dữ liệu:** ma trận người dùng × món từ `data.ratings` (chỗ chưa chấm để NaN, không phải 0; `rating_matrix` ở trên dùng 0 nên sửa lại, hoặc dùng `pivot_table`).
- **Cách làm:**
  1. Tính **tương đồng Pearson giữa các món** trên những người dùng đã chấm cả hai món (đặt ngưỡng tối thiểu số người chấm chung, ví dụ ≥ 5, nếu không thì sim = 0).
  2. Điểm của món i cho người dùng u = trung bình món i + trung bình có trọng số (theo sim) của độ lệch `rating − trung bình món j` qua **k món láng giềng** gần i nhất mà u đã chấm (chỉ lấy sim > 0).
- **Người dùng mới:** điểm = trung bình món hoặc `popularity()`.
- **Tham số cần chọn:** **số láng giềng k** (ví dụ 3, 5, 10, 20), ngưỡng số người chấm chung, shrinkage (tùy chọn).

### M4: Matrix Factorization, SVD hoặc ALS (dựa trên model)
- **Dữ liệu:** ma trận người dùng × món như M3.
- **Cách làm:**
  - Đơn giản: truncated SVD trên ma trận đã điền/trừ trung bình.
  - Tốt hơn: **ALS** (hoặc SGD) chỉ trên các ô đã chấm, có bias người dùng/món và regularization (tự viết bằng numpy đủ nhanh với 30 món).
- **Người dùng mới:** chưa có vector người dùng, dự phòng bằng bias món (độ phổ biến).
- **Bảng bắt buộc:** thử **số vector ẩn 5, 10, 20** (thêm regularization 2, 5, 10 nếu muốn) bằng `--grid f=5,10,20 --grid lam=2,5,10`, rồi chọn giá trị tốt nhất. Đặt seed khi khởi tạo.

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
- [ ] Đã chạy `chay_phuong_phap.py submissions\<file>.py`: có `outputs\<file>_scores.csv` và `results\<file>\metrics_dev.csv`.
- [ ] Đã viết đoạn mô tả theo `MAU_MO_TA.md`, có bảng thử tham số (M4: số vector ẩn 5, 10, 20).
- [ ] Cột **Vi phạm = 0%**, không có ghi chú "trả món bị loại trừ" hay "label sai".
- [ ] Không có (hoặc rất ít) ghi chú "thiếu món": luôn trả đủ 5 món khi `allowed()` có từ 5 món trở lên.
- [ ] Điểm **cao hơn cả 3 baseline**, và có điểm ở **cả 3 nhóm** (người dùng mới không bằng 0).
- [ ] `fit` dưới 300 giây, recommend dưới 200 ms mỗi truy vấn (xem cột *fit (s)* và *ms/truy vấn*).
- [ ] Không tự đọc file (`open`, `pd.read_csv`, ...), không truy cập mạng, không đọc `queries_*.csv`.
- [ ] Tham số đã chọn được ghi làm giá trị mặc định trong `__init__`.
- [ ] Chỉ dùng thư viện trong `requirements.txt`, hoặc đã báo nhóm trưởng cài thêm.
- [ ] Chạy 2 lần cho cùng một điểm (kết quả tái lập được).

## 7. Nộp bài

1. Gửi cho nhóm trưởng (Zalo / Drive) **4 thứ**: file `submissions\<ten>_<mx>.py`, `outputs\<file>_scores.csv`, `results\<file>\metrics_dev.csv` (kèm `tuning_dev.csv`), và đoạn mô tả nửa trang.
2. Ghi chú thêm nếu cần: thư viện cần cài thêm (nếu có).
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
