# Benchmark chung cho các model gợi ý món (M0–M6)

Mọi model đều được **học trên cùng dữ liệu**, **trả lời cùng bộ truy vấn**, và được **chấm bằng cùng chỉ số**. Nhờ vậy điểm của các model mới so sánh được với nhau.

- **Thành viên:** nộp file `.py` kèm bảng điểm, chỉ số và đoạn mô tả (xem `HUONG_DAN_TRAIN.md` mục 0).
- **Nhóm trưởng:** chạy và chấm tất cả bài nộp.

```
benchmark/
├─ README.md              quy chế (file này)
├─ HUONG_DAN_TRAIN.md     hướng dẫn cài môi trường, train từng model M1–M6, checklist nộp bài
├─ requirements.txt       thư viện cần cài
├─ interface.py           interface chung: Recommender, Query, DataBundle
├─ evaluate.py            script chấm chung
├─ chay_phuong_phap.py    thử tham số, xuất bảng điểm 30 cột + chỉ số (P@5, NDCG@5, Hit@5) cho 1 file
├─ MAU_MO_TA.md           mẫu đoạn mô tả nửa trang cho báo cáo
├─ build_data.py          (nhóm trưởng) dựng gói dữ liệu
├─ data/public/           dữ liệu phát cho mọi người (+ truy vấn dev có đáp án)
├─ data/private/          đáp án test, chỉ nhóm trưởng giữ, không phát
├─ submissions/           bài nộp: <ten>_<mx>.py, kèm _template.py và 3 baseline
├─ results/               kết quả chấm + bảng xếp hạng
├─ outputs/               bảng điểm <file>_scores.csv (tự sinh)
└─ goi_thanh_vien.zip     gói phát cho thành viên (không có data/private)
```

> ⚠️ **Dữ liệu người dùng hiện lấy từ khảo sát Google Form** (`data/public/VERSION.json` → `"nguon": "khảo sát"`, form ở `survey/tao_form.gs`). 51 người trả lời, loại 6 người chấm mọi món cùng 1 điểm, còn 45. `rating` là điểm 1–5 thật; món không có dòng là người đó chọn "Chưa ăn". Đủ hồ sơ và 3 nhóm truy vấn, nhưng mẫu nhỏ: dev chỉ có 9 người dùng cũ, 2 người dùng mới, 40 tình huống. Form không có câu hỏi đồng ý, cần xác nhận người trả lời đã được thông báo mục đích. Bản Cookpad trước đó (`rating` 4/5 = số lần đăng công thức) lưu ở `backup_cookpad_2026-12-22/` (gitignored).

## 1. Bài toán

Một **truy vấn** gồm các thông tin sau:
- **Người dùng:** `user_id`.
- **Ngữ cảnh (có thể có):**
  - thời tiết;
  - bữa;
  - ngân sách;
  - món vừa nhận diện từ ảnh (`anchor_label`, `anchor_image`).
- **Ràng buộc cứng:** ăn chay, dị ứng.
- **Danh sách loại trừ:** các món đã có trong lịch sử, hoặc chính món vừa chụp.

Model trả về **tối đa 5 món** (label), xếp từ nên gợi ý nhất trở xuống.

Có 3 nhóm truy vấn. Mỗi nhóm có trọng số như nhau trong điểm chung:

| Nhóm | Truy vấn có gì | Đáp án (món "đúng") | Kiểm tra khả năng |
|---|---|---|---|
| `warm`: người dùng cũ | user + ràng buộc; loại trừ các món đã chấm trong dữ liệu học | các món người đó chấm ≥ 4 sao nhưng bị giấu đi; gain = sao − 3 | cá nhân hóa từ lịch sử (CF, MF, LR) |
| `cold`: người dùng mới | user chưa có lịch sử, chỉ có hồ sơ (vùng, chay, dị ứng, ngân sách) | các món người đó chấm ≥ 4 sao | cold-start, dựa vào nội dung và hồ sơ |
| `scenario`: tình huống | user + thời tiết + bữa + ngân sách, đôi khi kèm món vừa chụp | 1–3 món người đó chọn trong tình huống này; gain = 1 | ngữ cảnh, món tương tự |

## 2. Dữ liệu (`data/public/`)

| File | Nội dung |
|---|---|
| `dishes.csv`, `nguyen_lieu.csv`, `labels.txt` | metadata 30 món (bản đã chốt), danh sách nguyên liệu, thứ tự 30 label |
| `users.csv` | `user_id, vung, an_chay, di_ung, ngan_sach`: hồ sơ **mọi** người dùng, kể cả người dùng mới |
| `ratings_train.csv` | `user_id, label, rating` (1–5): lịch sử dùng để học. Món chưa ăn thì không có dòng |
| `scenarios_train.csv` | `user_id, thoi_tiet, bua, ngan_sach, anchor_label, chon`: tình huống dùng để học (`chon` = 1–3 món, ngăn bằng `;`) |
| `queries_dev.csv` | truy vấn dev **kèm đáp án** (cột `relevant`), để tự chấm và tinh chỉnh |
| `image_emb.npy`, `image_index.csv` | embedding CLIP ViT-B/32 (512 chiều, đã chuẩn hóa L2) của 24,564 ảnh sau clean (Train/Validate/Test); dòng i ứng với ảnh i |
| `dish_emb.npy` | (30 × 512) trung bình embedding ảnh Train của mỗi món, theo thứ tự `labels.txt` |
| `VERSION.json` | nguồn dữ liệu, ngày dựng, số lượng |

Cách chia dữ liệu theo người dùng, seed cố định:
- 50% người dùng thuộc nhóm "học": toàn bộ dữ liệu của họ nằm trong `*_train.csv`.
- 25% người dùng thuộc nhóm dev, 25% thuộc nhóm test. Trong mỗi nhóm, 1/4 là người dùng mới (không có lịch sử). Người dùng cũ bị giấu 25% số đánh giá để làm đáp án.

## 3. Interface

```python
from interface import DataBundle, Query, Recommender

class Model(Recommender):
    name = "M3 Item-based CF"
    author = "An"

    def fit(self, data: DataBundle) -> None:        # gọi 1 lần
        super().fit(data)
        ...

    def recommend(self, query: Query, k: int = 5) -> list[str]:
        candidates = self.data.allowed(query)   # đã bỏ món vi phạm + món bị loại trừ
        ...
        return top_k_labels
```

Các tiện ích có sẵn trong `DataBundle`:
- `allowed(query)`: danh sách món được phép gợi ý.
- `violates(label, query)`: kiểm tra một món có vi phạm ràng buộc không.
- `image_vector(path)`: lấy embedding CLIP của một ảnh.
- `split_multi("cay;đậm đà")`: tách ô có nhiều giá trị.

Bắt đầu bằng cách copy `submissions/_template.py`. Trong file có ghi chú dữ liệu nên dùng cho từng model M1–M6.

## 4. Quy chế nộp bài

1. **Một file duy nhất:** `submissions/<ten>_<mx>.py`, ví dụ `an_m3.py`. File phải có `class Model(Recommender)` và đặt `name`, `author`.
2. **Chỉ dùng dữ liệu nhận qua `fit(data)`.** Không tự đọc file, không đọc `queries_*.csv` hay `data/private/`, không truy cập mạng, không nộp kèm file weights.
3. **Thư viện được dùng:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`. Muốn dùng `lightgbm` hoặc thư viện khác thì báo nhóm trưởng để cài trước.
4. **Giới hạn thời gian** (đo trên máy nhóm trưởng):
   - `fit()` ≤ 300 giây;
   - `recommend()` trung bình ≤ 200 ms mỗi truy vấn;
   - cả file ≤ 900 giây, quá thời gian thì bài bị loại.
5. **Kết quả phải tái lập được:** evaluator đã đặt seed 0 cho `random`, `numpy` và `torch`. Nếu tự tạo bộ sinh số ngẫu nhiên thì cũng dùng seed cố định.
6. **Không gợi ý món vi phạm** chay, dị ứng hoặc ngân sách. Cột *Vi phạm* trên bảng xếp hạng phải là 0%; bài vi phạm sẽ không được đưa vào hệ thống.
7. **Không tinh chỉnh theo test:** test chỉ được chấm 1 lần cuối do nhóm trưởng chạy. Tinh chỉnh tham số bằng dev.

## 5. Tự kiểm tra (thành viên)

**Lần đầu:** làm theo `HUONG_DAN_TRAIN.md` mục 1 để cài Python, tạo `.venv` và cài thư viện. Mục 4–6 của file đó hướng dẫn thử tham số và checklist trước khi nộp.

Giải nén `goi_thanh_vien.zip` vào thư mục `data-ag/` của bạn, rồi chạy:
```powershell
cd data-ag\benchmark
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe evaluate.py --only submissions\an_m3.py   # chấm file của bạn trên dev
..\.venv\Scripts\python.exe evaluate.py                                # chấm cả file của bạn lẫn các baseline
```
Kết quả nằm ở `results/leaderboard_dev.md`. Nếu bài lỗi, xem `results/dev/<file>.json` → `traceback`.

## 6. Cách chấm

| Chỉ số | Ý nghĩa |
|---|---|
| **Điểm** | trung bình **NDCG@5** của 3 nhóm truy vấn (warm, cold, scenario). Dùng để xếp hạng |
| CI 95% | khoảng tin cậy bootstrap của Điểm. **Hai model có CI chồng nhau thì chưa thể kết luận model nào tốt hơn** |
| NDCG theo nhóm | biết model mạnh ở cá nhân hóa, cold-start hay ngữ cảnh |
| P@5 / R@5 / Hit@5 | tỉ lệ món đúng trong 5 món / tỉ lệ đáp án được tìm thấy / có ít nhất 1 món đúng |
| Độ phủ | tỉ lệ trong 30 món từng được gợi ý (thấp tức là chỉ gợi ý vài món quen) |
| Vi phạm | tỉ lệ món gợi ý trái ràng buộc cứng, **phải bằng 0** |
| Ghi chú | trả món bị loại trừ, label sai, trả thiếu món, quá thời gian |

Các trường hợp đặc biệt:
- Món trùng, label sai hoặc món nằm trong `exclude` bị bỏ khỏi danh sách trước khi chấm, và được ghi vào cột Ghi chú.
- Trả ít hơn 5 món thì vẫn được chấm, nhưng thường bị điểm thấp hơn.

Các mốc tham chiếu có sẵn trong `submissions/`:
- `baseline_random.py`: chọn ngẫu nhiên;
- `baseline_popular.py`: món được nhiều người thích nhất;
- `m0_metadata.py`: recommender hiện tại của hệ thống (M0 + M5).

Model mới phải vượt các mốc này mới có ý nghĩa.

## 7. Dành cho nhóm trưởng

```powershell
cd data-ag\benchmark
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe build_data.py                       # dựng gói từ dữ liệu giả lập (seed 2026)
..\.venv\Scripts\python.exe build_data.py --survey D:\khao_sat   # dựng lại từ khảo sát thật
..\.venv\Scripts\python.exe build_data.py --pack-only            # chỉ đóng gói lại zip (sau khi sửa tài liệu/baseline)
..\.venv\Scripts\python.exe evaluate.py                          # chấm tất cả trên dev
..\.venv\Scripts\python.exe evaluate.py --split test             # chấm chính thức (cần data/private/)
```

Quy trình:
1. Chạy `build_data.py`, gửi `goi_thanh_vien.zip` cho nhóm, giữ `data/private/` lại.
2. Thành viên nộp file `.py`, bạn bỏ vào `submissions/`.
3. **Đọc qua code trước khi chạy**, vì evaluator sẽ thực thi file đó. Kiểm tra file có tự đọc file hoặc truy cập mạng không.
4. Chạy `evaluate.py` trên dev để kiểm tra bài chạy được, sau đó chạy `--split test` để chấm chính thức. Bảng xếp hạng nằm ở `results/leaderboard_test.md`.
5. Khi có khảo sát: chạy `build_data.py --survey ...`, gửi lại zip, rồi chấm lại toàn bộ.

### Định dạng khảo sát cho `--survey`

Xuất từ Google Form, chuẩn hóa thành 3 file UTF-8:

| File | Cột |
|---|---|
| `users.csv` | `user_id`, `vung` (Bắc/Trung/Nam), `an_chay` (có/không), `di_ung` (hải sản; đậu phộng; gluten; trứng; đậu nành; sữa, hoặc `không`), `ngan_sach` (VND/phần) |
| `ratings.csv` | `user_id`, `label` (đúng tên trong `labels.txt`), `rating` (1–5). Chưa ăn món nào thì **không ghi dòng** cho món đó |
| `scenarios.csv` | `user_id`, `thoi_tiet` (nóng/lạnh/mưa), `bua` (sáng/trưa/tối/ăn vặt), `ngan_sach`, `anchor_label` (món vừa chụp, có thể trống), `chon` (1–3 label, ngăn bằng `;`) |

Nguồn không phải khảo sát (vd. Cookpad, xem `crawl/cookpad.py`): `vung`, `an_chay` được để trống, `scenarios.csv` chỉ cần dòng tiêu đề, thêm `--source Cookpad`.

`build_data.py --survey` sẽ kiểm tra định dạng và báo lỗi cụ thể trước khi chia dữ liệu.
