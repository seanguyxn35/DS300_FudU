# Clean dữ liệu ảnh 30VNFoods

Plan gốc: [PLAN.md](PLAN.md). Ảnh gốc trong `Images/` **không bị sửa**. Kết quả nằm trong `Images_clean/`, ảnh bị loại nằm trong `quarantine/<lý do>/`.

## Cách chạy
```powershell
# từ thư mục gốc data-ag, venv đã có sẵn trong .venv
cd cleaning
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe 00_inventory.py
..\.venv\Scripts\python.exe 01_integrity.py
..\.venv\Scripts\python.exe 02_quality.py
..\.venv\Scripts\python.exe 04_outliers.py    # CLIP; chạy TRƯỚC bước 3 để bước 3 xác minh được cặp vùng xám
..\.venv\Scripts\python.exe 03_duplicates.py
..\.venv\Scripts\python.exe 05_export.py
..\.venv\Scripts\python.exe 06_verify.py
..\.venv\Scripts\python.exe 07_review_page.py   # sinh review.html để review tay
..\.venv\Scripts\python.exe 08_pack_kaggle.py --user <kaggle_username>   # -> kaggle_upload/ + kaggle_upload.zip
```
Notebook train trên Kaggle: `kaggle_train.ipynb` (ConvNeXt-Tiny, class weights, AMP, đánh giá trên Test).
Mỗi bước đọc và ghi `manifest.csv` (1 dòng / ảnh), chạy lại được.
- `04_outliers.py` cache embedding trong `clip_emb.npy`.
- `03_duplicates.py` dùng lại pHash đã tính.
- Notebook `report.ipynb` chứa bảng và biểu đồ trước/sau.

## Kết quả

| | Trước | Sau | Loại |
|---|---:|---:|---:|
| Train | 17,581 | 17,176 | 405 |
| Validate | 2,515 | 2,481 | 34 |
| Test | 5,040 | 5,040 | 0 (đóng băng) |
| **Tổng** | **25,136** | **24,697** | **439** |

| Lý do loại (chỉ áp dụng cho Train/Val) | Số ảnh |
|---|---:|
| `dup_same_split`: trùng trong cùng split, giữ bản lớn nhất | 170 |
| `leak_test`: trùng với ảnh trong Test | 133 |
| `label_conflict`: cùng một ảnh nhưng mang 2 nhãn khác nhau | 82 |
| `leak_val`: Train trùng với Val | 52 |
| `too_small`: cạnh ngắn < 100px | 2 |

**Leakage trong dữ liệu gốc** (số nhóm ảnh trùng cùng nhãn có mặt ở cả 2 split):

| Cặp split | Số nhóm |
|---|---:|
| Train ↔ Test | 112 |
| Train ↔ Val | 49 |
| Val ↔ Test | 16 |

Ngoài ra có 56 nhóm nhãn mâu thuẫn. Các cặp hay gặp: Bánh đúc/Bánh giò, Bún bò Huế/Bún riêu, Bánh chưng/Bánh tét, Bánh căn/Bánh khọt.

**Không có vấn đề:**
- Không có file hỏng.
- Mọi ảnh đều ở mode RGB.
- Không có ảnh trắng/đen trơn: độ lệch chuẩn mức xám thấp nhất là 19.7.

**Đã convert sang JPEG RGB chuẩn:** 130 ảnh, gồm:
- 120 ảnh PNG và 2 ảnh BMP mang đuôi `.jpg`;
- 7 ảnh JPEG dạng MPO;
- 6 ảnh có cờ xoay EXIF (có ảnh vừa thuộc nhóm này vừa thuộc nhóm khác).

## Thay đổi so với plan (dựa trên dữ liệu thực tế)
- **pHash ≤ 6 chưa đủ.** Khi xem bằng mắt, các cặp có khoảng cách 8 phần lớn vẫn là ảnh trùng, nhưng cũng có cặp sai. Vì vậy cặp có pHash 7–10 chỉ được nhận là trùng khi cosine CLIP ≥ 0.95. Đã kiểm tra bằng mắt 16 cặp khó nhất ở `review/_pairs_verified_hardest.jpg`: cả 16 đều đúng là trùng. Nhờ vậy tìm thêm được 55 cặp.
- **Tỉ lệ khung hình > 3 không bị loại.** 14 ảnh này đều là banner 1170×300 nhưng vẫn chụp đúng món, nên chỉ gắn cờ `wide` để review.
- **Bỏ ngưỡng loại ảnh "trắng trơn".** Ngưỡng này không bắt được ảnh nào.
- **Siết cờ nghi sai nhãn.** Điều kiện ban đầu `margin < 0, kNN ≤ 2` gắn cờ 2,790 ảnh, chủ yếu là các món nước mà CLIP khó phân biệt. Điều kiện mới là `margin < -0.05` và `kNN cùng nhãn ≤ 1/10`, còn 470 ảnh. Xem bằng mắt thì phần lớn đúng là ảnh lạc lớp.

## Việc còn lại: review tay
`review_todo.csv` liệt kê 967 ảnh Train/Val được giữ nhưng có cờ cần xem lại:

| Cờ | Ý nghĩa | Số ảnh Train/Val |
|---|---|---:|
| `blur` | thuộc 2% ảnh mờ nhất | 390 |
| `mislabel` | CLIP nghi sai nhãn | 359 |
| `small` | cạnh ngắn 100–223px | 271 |
| `nonfood` | CLIP nghi không phải đồ ăn | 52 |
| `wide` | tỉ lệ khung hình > 3 | 11 |

Một ảnh có thể có nhiều cờ, nên tổng các cờ lớn hơn 967. Các số 63 và 470 ở phần trên tính trên cả Test và trên các ảnh đã bị loại vì trùng.

Lưới thumbnail để xem nhanh nằm ở `review/flag_*.jpg`.

Cách review bằng trang `review.html` (sinh bởi `07_review_page.py`):
1. Mở `review.html` bằng Chrome hoặc Edge.
2. Chọn tab theo cờ, rồi click ảnh để đánh dấu:
   - click 1 lần: LOẠI;
   - click 2 lần: GIỮ;
   - click 3 lần: bỏ chọn.
3. Bấm "Tải manual_review.csv" và lưu file vào `cleaning/`.
4. Chạy lại `05_export.py` rồi `06_verify.py`.

Cách thủ công: điền cột `decision` (`drop`/`keep`) trong `review_todo.csv` rồi lưu thành `manual_review.csv`.

Gợi ý: ưu tiên review `nonfood` (ví dụ `Nem chua/541` là ly cà phê, `Banh mi/1277` là mặt tiền cửa hàng), rồi đến `mislabel`.

Tập Test có 234 ảnh có vấn đề, trong đó 199 ảnh nằm trong nhóm trùng. Các ảnh này chỉ được ghi vào cột `test_issue` của manifest để báo cáo, không loại.

## Khi train
Sau khi clean, lớp đông nhất trong Train vẫn gấp 3.42 lần lớp ít nhất (Bún bò Huế 1,044 ảnh so với Bánh pía 305 ảnh). Nên dùng class weights hoặc weighted sampler thay vì xóa bớt ảnh.
