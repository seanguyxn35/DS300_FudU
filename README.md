# DS300 Fud&U: nhận diện món ăn Việt và gợi ý món

Hệ thống 2 tầng: ảnh món ăn → nhận diện (30 món, dataset 30VNFoods) → gợi ý top-5 món. Repo này đang ở giai đoạn **làm 4 phương pháp gợi ý M1–M4** để so sánh trong báo cáo.

## Phân công (1 tuần)

| Người | Phương pháp | File nộp |
|---|---|---|
| **Thành Nhân** | M1: cosine 30×30 trên `dish_emb` | `benchmark/submissions/thanhnhan_m1.py` |
| **Chí Nhân** | M2: Logistic Regression | `benchmark/submissions/chinhan_m2.py` |
| **Trí** | M3: Item-based CF, tương đồng Pearson | `benchmark/submissions/tri_m3.py` |
| **Hải** | M4: Matrix Factorization (SVD hoặc ALS) | `benchmark/submissions/hai_m4.py` |
| Nhóm trưởng | Chấm test, gộp bảng so sánh, M6 Hybrid | |

Làm phần **cơ bản** trước. Phần mở rộng chỉ làm khi còn thời gian.

| Mốc | Việc |
|---|---|
| Ngày 1 | Cài môi trường, chạy `evaluate.py` ra đúng 0.656 (phổ biến) / 0.402 (M0) / 0.360 (ngẫu nhiên) |
| Ngày 2–4 | Viết `fit` và `score`, thử tham số |
| Ngày 5 | Chạy bản chính thức, nộp 4 thứ |
| Ngày 6–7 | Nhóm trưởng gộp và chấm test; bạn chỉnh đoạn mô tả nếu cần |

## Mỗi người nộp 4 thứ

1. **File code** `benchmark/submissions/<ten>_<mx>.py` (copy từ `_template.py`). `fit(data)` học từ dữ liệu train; `score(user_id)` trả mảng 30 điểm, vị trí i ứng với dish_id i+1. Phải có phương án dự phòng cho **người dùng mới** (chưa có đánh giá nào).
2. **Bảng điểm** `benchmark/outputs/<file>_scores.csv` (45 user × 30 cột). Sinh tự động, không làm tay.
3. **Chỉ số** `benchmark/results/<file>/metrics_dev.csv`: Precision@5, NDCG@5, Hit@5. Sinh tự động.
4. **Đoạn mô tả nửa trang** theo `benchmark/MAU_MO_TA.md`: ý tưởng, đầu vào, tham số đã chọn và lý do, kết quả.

## Bắt đầu (Windows, PowerShell)

```powershell
git clone https://github.com/seanguyxn35/DS300_FudU.git
cd DS300_FudU
git checkout <ten>_<mx>                        # nhánh của bạn đã tạo sẵn, ví dụ: git checkout tri_m3
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r benchmark\requirements.txt
cd benchmark
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe evaluate.py       # phải thấy 3 baseline: 0.656, 0.402, 0.360
```
Cần Python 3.11 trở lên. Chi tiết và cách xử lý lỗi: `benchmark/HUONG_DAN_TRAIN.md`.

## Quy trình làm việc

```powershell
copy submissions\_template.py submissions\tri_m3.py     # đổi tên theo bảng trên, rồi sửa code
# thử tham số: mỗi --grid là 1 tham số của __init__
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py --grid k=3,5,10,20
# ghi tham số đã chọn làm giá trị mặc định trong __init__, rồi xuất sản phẩm:
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py
..\.venv\Scripts\python.exe evaluate.py --only submissions\tri_m3.py   # kiểm tra như máy chấm
```
Nộp: commit **chỉ file của bạn** lên nhánh của bạn rồi push, hoặc gửi 4 thứ cho nhóm trưởng qua Zalo.
```powershell
git add benchmark/submissions/tri_m3.py benchmark/outputs/tri_m3_scores.csv benchmark/results/tri_m3 benchmark/mo_ta_tri_m3.md
git commit -m "M3: Item-CF Pearson"
git push -u origin tri_m3
```

## Gợi ý riêng cho từng người

**Thành Nhân, M1.** Tính ma trận cosine 30×30 từ `data.dish_emb`. Điểm món = độ giống với các món user đã thích (rating ≥ 4, trọng số rating − 3). User mới: độ phổ biến. Thử số món gần nhất giữ lại và có trừ vector trung bình hay không. Code kNN ảnh bạn đã nộp giữ làm phần mở rộng, không thay cho bản chính. Code cũ chưa có `score()`, cần bổ sung. Nếu M1 không vượt baseline phổ biến thì ghi đúng như vậy.

**Chí Nhân, M2.** Đặc trưng món từ `data.dishes` cộng embedding (giảm chiều bằng PCA/SVD xuống vài thành phần), cộng hồ sơ user (vùng, ăn chay, ngân sách) và đặc trưng chéo (cùng vùng, giá so với ngân sách). Nhãn = `rating >= 4`. Chuẩn hóa bằng `StandardScaler`, đặt `random_state=0`. Thử `C` trong 0.01–10 và số thành phần PCA. Model dùng hồ sơ nên tự tính được cho user mới.

**Trí, M3.** Dựng ma trận user × món từ `data.ratings`, ô chưa chấm để NaN (không để 0). Pearson giữa các món trên những user đã chấm cả hai, đặt ngưỡng số người chấm chung (ví dụ ≥ 5). Điểm = trung bình món cộng độ lệch có trọng số qua k láng giềng. Thử k trong 3, 5, 10, 20. User mới: dùng trung bình món.

**Hải, M4.** ALS hoặc SVD trên cùng ma trận, nên có bias user/món và regularization (tự viết bằng numpy là đủ). Bảng thử bắt buộc: **số vector ẩn 5, 10, 20**, ví dụ `--grid f=5,10,20 --grid lam=2,5,10`. Đặt seed khi khởi tạo. User mới: dùng bias món.

## Quy tắc

- **Không push lên `main`.** Mỗi người làm trên nhánh riêng đã tạo sẵn: `thanhnhan_m1`, `chinhan_m2`, `tri_m3`, `hai_m4`. Chỉ nhóm trưởng gộp vào `main`.
- Chỉ dùng dữ liệu nhận qua `fit(data)`. Không tự chia lại dữ liệu, không tự đọc file, không đọc `queries_*.csv`, không truy cập mạng.
- Chỉ chọn tham số trên dev. Test do nhóm trưởng chấm một lần cuối.
- Chỉ sửa file của mình. Muốn đổi `interface.py`, `evaluate.py`, `chay_phuong_phap.py` thì báo nhóm trưởng.
- Không commit ảnh, `*.pt`, `.venv`, `benchmark/data/private/`. Cột Vi phạm trên bảng xếp hạng phải là 0%.
- Dữ liệu hiện lấy từ **khảo sát Google Form** (45 người, điểm 1–5, xem đầu `benchmark/README.md`). Dev chỉ có 9 user cũ, 2 user mới và 40 tình huống nên chênh lệch nhỏ giữa các phương pháp là nhiễu. Đừng chạy theo từng 0.01 điểm.

## Dữ liệu nằm ở đâu

| Cần gì | Ở đâu |
|---|---|
| Dữ liệu cho M1–M4 | `benchmark/data/public/` (`ratings_train.csv`, `users.csv`, `dishes.csv`, `dish_emb.npy`, `scenarios_train.csv`, `queries_dev.csv`, ...) |
| Quy chế, interface, cách chấm | `benchmark/README.md`, `benchmark/interface.py`, `benchmark/evaluate.py` |
| Hướng dẫn chi tiết từng bước | `benchmark/HUONG_DAN_TRAIN.md` |
| Metadata gốc của 30 món | `recommend/dishes.csv` |
| Ảnh sau clean, train nhận diện | không có trong repo (gitignore); nhóm trưởng giữ |

Tiến độ chung và nhật ký: `TIEN_DO.md`.
