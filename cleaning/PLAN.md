# Plan: Clean dữ liệu ảnh `Images/` (30VNFoods)

## Context
Thư mục `Images/` là dataset phân loại 30 món ăn Việt (MIT, Quan Dang 2021), được crawl từ web (nguồn nằm trong `Urls/<class>.txt`).
- 25,136 file `.jpg`, ~4.3 GB, chia sẵn `Train / Validate / Test` (~70/10/20), mỗi split có 30 folder class giống nhau.
- Tên file là số (`1.jpg`, `100.jpg`, …) và có khoảng trống trong dãy số → có lẽ đã bị lọc sơ trước đó.
- Kích thước file từ 3.6 KB đến 9.7 MB; có 18 file < 5 KB (nghi là thumbnail/ảnh lỗi).
- Đã quét magic bytes: 25,014 file là JPEG thật, **120 file là PNG** và **2 file là BMP** dù đều mang đuôi `.jpg`.
- Mất cân bằng lớp: Train `Bun bo Hue` 1071 ảnh, `Banh pia` 310 ảnh (~3.5×).

Vì ảnh được crawl, các lỗi hay gặp là: file hỏng, sai định dạng, ảnh trùng (trong một class, giữa các class, **rò rỉ giữa Train/Val/Test**), ảnh quá nhỏ hoặc quá mờ, ảnh không phải đồ ăn (logo, banner, chữ), và gán nhãn sai.
**Mục tiêu:** có một bản dataset sạch kèm báo cáo, để train model phân loại, mà **không đụng tới dữ liệu gốc**.

## Nguyên tắc
- **Không xóa ảnh gốc.** Mọi bước chỉ ghi kết quả vào `manifest.csv`. Cuối cùng mới copy ảnh hợp lệ sang `Images_clean/`, còn ảnh bị loại được copy vào `quarantine/<lý do>/` để xem lại.
- Mỗi bước là một script hoặc notebook cell idempotent, chạy lại được.
- Ngưỡng (threshold) phải chọn dựa trên phân phối thực tế, không đoán trước.
- **Tập Test được đóng băng.** Không loại ảnh nào khỏi Test, kể cả khi Test có vấn đề; các vấn đề đó chỉ ghi vào báo cáo. Nhờ vậy kết quả vẫn so được với paper gốc 30VNFoods. Mọi quyết định loại ảnh chỉ áp dụng cho Train và Validate.
- **Mọi bước dùng chung một hàm `load_image()`** đặt trong `cleaning/utils.py`. Hàm này mở ảnh, gọi `ImageOps.exif_transpose`, rồi convert sang RGB (ảnh RGBA thì ghép lên nền trắng, GIF thì lấy frame đầu). Quality, hash, CLIP và export đều nhìn thấy cùng một ảnh đã xoay đúng chiều.

## Cấu trúc đề xuất
```
data-ag/
  Images/                 # gốc, read-only
  Images_clean/           # output cuối (Train/Validate/Test/<class>)
  quarantine/<reason>/    # ảnh bị loại, để review
  cleaning/
    utils.py              # load_image(): exif_transpose + RGB, dùng ở mọi bước
    00_inventory.py
    01_integrity.py
    02_quality.py
    03_duplicates.py
    04_outliers.py        # tùy chọn (CLIP)
    05_export.py
    manifest.csv          # 1 dòng/ảnh, mỗi bước thêm cột
    report.ipynb          # biểu đồ + thống kê trước/sau
```
Thư viện cần cài: `pillow`, `numpy`, `pandas`, `imagehash`, `opencv-python`, `tqdm`, `matplotlib`; thêm `open_clip_torch` + `torch` nếu làm bước 4. (Máy đang có Python 3.14; nếu `torch`/`opencv` chưa có wheel cho 3.14 thì dùng venv Python 3.11/3.12.)

## Các bước

### Bước 0: Inventory → `manifest.csv`
Mỗi ảnh một dòng với các cột: `path, split, label, filename, size_bytes`. Thống kê số ảnh theo class và split để có baseline "trước khi clean".

### Bước 1: Integrity (lỗi bắt buộc phải loại)
- Đọc magic bytes để biết định dạng thật (JPEG/PNG/GIF/WEBP/HTML/khác), lưu vào cột `real_format`.
- `PIL.Image.open().verify()` rồi `load()` lại lần nữa để bắt file bị cắt cụt. Lưu `is_corrupt`.
- Lưu `width, height, mode` (RGB/L/RGBA/P/CMYK) và `n_frames` (GIF động).
- **Xử lý:**
  - File hỏng, file HTML hoặc file rỗng → loại.
  - Sai định dạng (120 PNG, 2 BMP) hoặc mode không phải RGB → **giữ lại**. `load_image()` xử lý khi đọc, và bước export ghi lại thành RGB JPEG.
  - Lưu thêm cột `exif_orientation` để biết bao nhiêu ảnh đã được xoay.
  - File hỏng nằm trong Test thì không loại, chỉ ghi vào báo cáo (vì Test được đóng băng).

### Bước 2: Quality (chất lượng thấp)
Tính các metric sau rồi vẽ histogram để chọn ngưỡng:
- `min_side = min(w, h)`. Gợi ý loại nếu `< 100px`, xem lại nếu `< 224px`. 18 file < 5 KB gần như chắc chắn rơi vào nhóm này.
- `aspect = max/min`. Gợi ý loại nếu `> 3` (banner, ảnh dọc ghép nhiều ảnh).
- Độ mờ: variance of Laplacian (OpenCV), tính trên ảnh xám **sau khi resize cạnh ngắn về 512px**. Giá trị Laplacian phụ thuộc độ phân giải, nên phải đưa về cùng kích thước thì ảnh 4000px và ảnh 300px mới so sánh được. Chỉ đánh dấu **review** những ảnh nằm ở ~1–2% thấp nhất, vì ảnh đồ ăn chụp cận thường mềm tự nhiên.
- Độ sáng / độ tương phản: mean và std của ảnh xám. Đánh dấu ảnh gần như đen/trắng hoàn toàn (std rất thấp).
- (Tùy chọn) Tỉ lệ vùng chữ, watermark: bỏ qua ở vòng đầu.

### Bước 3: Duplicates (quan trọng nhất)
- **Trùng tuyệt đối:** MD5 trên bytes.
- **Gần trùng** (resize, nén lại, watermark khác, xoay theo EXIF): `imagehash.phash` (64-bit) tính trên ảnh trả về từ `load_image()`, tức là đã qua `exif_transpose`. Nhờ vậy một bản có cờ xoay EXIF và một bản đã xoay sẵn vẫn được nhận là trùng. Dùng Hamming distance ≤ ~6 để so, so Hamming distance ≤ ~6 bằng BK-tree hoặc so theo bucket. 25k ảnh nên brute-force theo numpy bit-matrix vẫn chạy được.
- Gom các ảnh trùng thành nhóm (union-find), rồi phân loại từng nhóm:
  1. **Cùng class, cùng split:**
     - Train hoặc Val → giữ ảnh có độ phân giải lớn nhất, loại phần còn lại.
     - Test → giữ nguyên, chỉ báo cáo.
  2. **Cùng class, khác split (leakage)** → ưu tiên **Test > Validate > Train**:
     - Trùng với Test → loại bản ở Train/Val, Test giữ nguyên.
     - Trùng giữa Train và Val → giữ bản ở Val, loại bản ở Train.
     - Train chỉ mất khoảng vài chục ảnh, nhưng Test chính thức không đổi nên kết quả so được với paper. Điểm này nên ghi rõ trong báo cáo.
  3. **Khác class (nhãn mâu thuẫn)** → đưa vào `quarantine/label_conflict/` để review tay:
     - Loại các bản ở Train/Val.
     - Nếu xung đột có ảnh thuộc Test thì bản Test giữ nguyên, chỉ báo cáo.
- Cuối bước, xuất bảng số cặp leakage giữa Train↔Val, Train↔Test, Val↔Test. Đây là con số đáng đưa vào báo cáo.

### Bước 4: Outliers / sai nhãn (tùy chọn, nên làm)
- Trích embedding bằng CLIP (ViT-B/32) cho tất cả ảnh (GPU vài phút, CPU khoảng 30–60 phút).
- **Không phải đồ ăn:** zero-shot với prompt `"a photo of food"` so với `"text / logo / menu / people / restaurant interior"`. Đánh dấu ảnh mà nhãn non-food thắng.
- **Nghi sai nhãn:** cosine của ảnh tới centroid class mình so với centroid các class khác. Nếu gần class khác hơn rõ rệt thì đánh dấu. Có thể kèm zero-shot với tên món (`"a photo of Vietnamese dish Banh xeo"`).
- Kết quả bước này **chỉ để review**, không tự động loại. Xuất grid thumbnail (vd. 10×10) cho mỗi class để xem nhanh, sau đó ghi quyết định vào cột `manual_decision`.

### Bước 5: Export + báo cáo
- Cột `keep` = không bị loại ở bước 1–3 và `manual_decision != drop`.
- Copy hoặc convert sang `Images_clean/<split>/<class>/<filename>.jpg` (RGB, JPEG quality 95). Tùy chọn: resize để cạnh dài ≤ 1024px, giúp giảm 4.3 GB và train nhanh hơn.
- Ảnh bị loại được copy vào `quarantine/<reason>/<split>_<class>_<filename>`.
- `report.ipynb`:
  - bảng số ảnh theo class × split, trước và sau;
  - số ảnh bị loại theo từng lý do;
  - ma trận leakage;
  - phân phối kích thước;
  - mất cân bằng lớp sau khi clean.
- **Không** cân bằng lớp bằng cách xóa ảnh. Mất cân bằng được xử lý lúc train (class weights / weighted sampler / augmentation), chỉ ghi chú điều này trong báo cáo.

## Verification
- `manifest.csv` có đúng 25,136 dòng và mọi ảnh đều có quyết định cuối cùng.
- Chạy lại bước 1 trên `Images_clean/` → 0 file hỏng, 100% là JPEG RGB.
- Chạy lại bước 3 trên `Images_clean/`:
  - 0 ảnh trùng giữa các split;
  - 0 nhóm trùng khác class trong Train/Val.
- Số ảnh và tên file trong `Images_clean/Test` khớp 100% với `Images/Test`.
- Unit check nhỏ cho `load_image()` và pHash: lấy một ảnh, tạo bản xoay 90° kèm cờ EXIF Orientation; hai bản phải ra cùng pHash. Ảnh 4000px và bản resize 300px của nó phải cho độ mờ xấp xỉ nhau.
- Xem ngẫu nhiên khoảng 30 ảnh trong mỗi thư mục `quarantine/<reason>/` để kiểm tra ngưỡng không loại nhầm quá nhiều. Nếu nhầm nhiều thì chỉnh ngưỡng và chạy lại.
- (Tùy chọn) Train một baseline nhanh (vd. ResNet18 / EfficientNet-B0 fine-tune vài epoch) trên dữ liệu gốc và trên dữ liệu đã clean, so sánh accuracy trên Test đã khử leakage.
