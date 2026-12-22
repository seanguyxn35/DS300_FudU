# Tiến độ đồ án: Nhận diện món ăn Việt → Gợi ý món

_Cập nhật lần cuối: 2026-12-22_

Hệ thống gồm 2 tầng:

1. **Nhận diện**: ảnh món ăn → 1 trong 30 món (dataset 30VNFoods).
2. **Gợi ý**: từ món vừa nhận diện, ngữ cảnh (thời tiết, bữa, vùng, ngân sách, ăn chay, dị ứng) và sở thích người dùng → top-5 món nên ăn kèm lý do.

## Giải pháp và mức độ hoàn thành

| Thành phần | Vai trò | Trạng thái | Hiện có | Còn thiếu |
| --- | --- | --- | --- | --- |
| **Nhận diện ảnh** | CLIP / EfficientNet nhận diện 30 món Việt | ✅ Xong, vượt yêu cầu | EfficientNet-B0 90.7%, **ConvNeXt-Tiny 91.4%** trên Test 5,040 ảnh (mục 2) | Đo lại CLIP linear probe trên **cùng tập Test** để so 3 model công bằng |
| **M1** kNN trên embedding ảnh | Content-based, dựa trên bộ nhớ | ⬜ Chưa làm, **đã có dữ liệu** | Embedding CLIP ViT-B/32 của cả 25,136 ảnh: `cleaning/clip_emb.npy` (512 chiều) + `clip_paths.txt` | Code kNN: ảnh → ảnh gần nhất → món; hồ sơ người dùng = trung bình embedding các ảnh đã chụp → món gần nhất |
| **M2** LR/LightGBM theo người dùng | Content-based, dựa trên model | ⛔ Bị chặn | Đặc trưng món có sẵn trong `dishes.csv` | **Dữ liệu người dùng**: tương tác người dùng–món, đặc trưng người dùng. Chưa cài `lightgbm` |
| **M3** Item-based CF | Collaborative Filtering, dựa trên bộ nhớ | ⛔ Bị chặn | — | **Ma trận đánh giá người dùng × 30 món** |
| **M4** Matrix Factorization | Collaborative Filtering, dựa trên model | ⛔ Bị chặn | — | Như M3 |
| **M5** Context-aware | Gợi ý theo bữa, thời tiết, ngân sách, chế độ chay | ✅ Phần lớn | `recommender.py`: lọc chay, dị ứng, ngân sách; chấm điểm theo thời tiết, bữa, vùng; 22 test PASS (mục 3) | Số liệu đánh giá; tự lấy giờ để suy ra bữa; dữ liệu thời tiết chưa đủ phân biệt (17/30 món "mọi thời tiết") |
| **M6** Hybrid | Kết hợp nội dung, bối cảnh, sở thích; trọng số đổi theo mức hiểu người dùng | ⚠️ Một phần | 0.6 × độ giống món + 0.4 × ngữ cảnh, **trọng số cố định** | Thành phần sở thích (từ M1–M4); trọng số thích ứng, vd trọng số CF = n/(n+k) với n là số tương tác của người dùng |
| **LLM** | Sinh lý do bằng tiếng Việt, hiểu câu hỏi tự nhiên | ⬜ Chưa làm | Lý do sinh theo mẫu cố định, giữ làm phương án dự phòng | Chọn API hay model local (GPU 4 GB chỉ chạy được model nhỏ); câu hỏi tự nhiên → `Context`; viết lại lý do **chỉ dựa trên** dữ liệu trong `dishes.csv` |

**Điểm nghẽn chính: chưa có dữ liệu người dùng.**
- M2, M3, M4 và phần thích ứng của M6 đều cần ma trận người dùng × món. Trong `data-ag/` và `Data/` hiện không có dữ liệu này.
- Thiếu dữ liệu này thì cũng chưa đánh giá được recommender nào bằng Precision@K hay NDCG. Muốn so M1–M6 trong báo cáo thì bắt buộc phải có.

Hướng xử lý:
- **Khảo sát thật (ưu tiên):** Google Form để mỗi người chấm 30 món theo thang 1–5, kèm hồ sơ ngắn (vùng, ăn chay, dị ứng, ngân sách, bữa hay ăn). Cần khoảng 50–100 người trả lời.
- **Người dùng giả lập:** chỉ dùng để bổ sung, và phải ghi rõ trong báo cáo. CF/MF học trên dữ liệu giả lập chỉ học lại đúng quy tắc đã dùng để sinh ra dữ liệu.

**Recommender hiện tại** tính độ giống dựa trên metadata trong `dishes.csv`. Phần này không khớp hẳn với M1 hay M2, nên được dùng làm **baseline content-based (M0)** để so với M1–M6.

## Tổng quan

| #   | Hạng mục                            | Trạng thái                                                               | Kết quả / file chính                                |
| --- | ----------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------- |
| 1   | Clean dữ liệu ảnh                   | ✅ Xong                                                                  | `Images_clean/`, `cleaning/manifest.csv`            |
| 2   | Review tay ảnh nghi vấn             | ✅ Xong (213 ảnh ưu tiên)                                                | `cleaning/manual_review.csv`                        |
| 3   | Đóng gói dữ liệu train (ảnh 384px)  | ✅ Xong                                                                  | `kaggle_upload/`, `kaggle_upload.zip`               |
| 4   | Train model nhận diện               | ✅ Xong (2 model)                                                        | `runs/efficientnet_b0/`, `runs/convnext_tiny/`      |
| 5   | Code recommender + test             | ✅ Xong (22/22 test PASS)                                                | `recommend/recommender.py`                          |
| 6   | Bộ khung soạn `dishes.csv`          | ✅ Xong (schema đã sửa theo feedback)                                    | `recommend/dishes_template.csv`, `DISHES_SCHEMA.md` |
| 7   | Điền `dishes.csv` (metadata 30 món) | ✅ Xong, validator 0 lỗi. ⚠️ Do AI điền, **nhóm cần kiểm chứng số liệu** | `recommend/dishes.csv`                              |
| 8   | Demo end-to-end ảnh → gợi ý         | ✅ Chạy được (4 kịch bản)                                                | `recommend/predict_and_recommend.py`                |
| 9   | Báo cáo (template ACL)              | ⬜ Chưa bắt đầu                                                          | `../báo cáo/`                                       |
| 10  | Khảo sát dữ liệu người dùng         | ⬜ Chưa làm, **đang chặn M2, M3, M4, M6**                                | (dự kiến) `recommend/ratings.csv`, `users.csv`      |
| 11  | M1 kNN trên embedding ảnh           | ⬜ Chưa làm (đã có embedding)                                            | `cleaning/clip_emb.npy`                             |
| 12  | M2 / M3 / M4                        | ⛔ Chờ bước 10                                                           |                                                     |
| 13  | M5 Context-aware                    | ✅ Phần lớn (thiếu đánh giá)                                             | `recommend/recommender.py`                          |
| 14  | M6 Hybrid thích ứng                 | ⚠️ Một phần (trọng số cố định)                                           | `recommend/recommender.py`                          |
| 15  | Khung đánh giá recommender          | ⬜ Chưa làm (Precision@K, NDCG, độ phủ), chờ bước 10                     |                                                     |
| 16  | LLM sinh lý do, hiểu câu hỏi        | ⬜ Chưa làm, cần chọn API hay model local                                |                                                     |
| 17  | Benchmark chung (dữ liệu + interface + chấm) | ✅ Xong, đang dùng dữ liệu **khảo sát** (45 người)    | `benchmark/`, `benchmark/goi_thanh_vien.zip`        |

## 1. Dữ liệu

### Kết quả clean (sau khi áp dụng review tay)

| Split    |        Gốc |  Sau clean |       Đã loại |
| -------- | ---------: | ---------: | ------------: |
| Train    |     17,581 |     17,062 |           519 |
| Validate |      2,515 |      2,462 |            53 |
| Test     |      5,040 |      5,040 | 0 (đóng băng) |
| **Tổng** | **25,136** | **24,564** |       **572** |

| Lý do loại (chỉ áp dụng cho Train/Val)            | Số ảnh |
| ------------------------------------------------- | -----: |
| `dup_same_split`: trùng trong cùng split          |    170 |
| `leak_test`: trùng với ảnh Test                   |    133 |
| `manual`: loại khi review tay                     |    133 |
| `label_conflict`: cùng ảnh nhưng 2 nhãn khác nhau |     82 |
| `leak_val`: Train trùng với Val                   |     52 |
| `too_small`: cạnh ngắn < 100px                    |      2 |

**Nguyên tắc đã áp dụng:**

- **Không sửa ảnh gốc** trong `Images/`. Mọi quyết định giữ hay loại được ghi trong `cleaning/manifest.csv`, mỗi ảnh một dòng.
- **Test đóng băng, không loại ảnh nào.** Khi có trùng lặp, ưu tiên giữ bản ở Test, rồi Validate, cuối cùng mới đến Train. Có 234 ảnh Test có vấn đề; chúng chỉ được ghi vào cột `test_issue` để báo cáo.
- **Phát hiện trùng lặp** bằng pHash ≤ 6. Cặp có pHash 7–10 chỉ được tính là trùng khi cosine CLIP ≥ 0.95.
- **Ảnh nghi sai nhãn hoặc không phải đồ ăn** được CLIP gắn cờ rồi review tay.
- **Mọi bước đều áp dụng `exif_transpose`** khi đọc ảnh.
- **`06_verify.py` PASS toàn bộ.**

**Còn lại (không bắt buộc):** 834 ảnh Train/Val vẫn mang cờ `blur`, `small`, `mislabel`, `nonfood` hoặc `wide`, nhưng chưa được review. Đợt review tay vừa rồi đã xử lý nhóm ưu tiên (`nonfood`, `mislabel`).

## 2. Model nhận diện

Cấu hình chung khi train:

- Ảnh 224px, AMP fp16, AdamW + OneCycleLR.
- Class-weighted cross-entropy, label smoothing 0.1, augmentation TrivialAugmentWide.
- Chọn checkpoint theo macro-F1 trên Validate.
- Máy train: RTX 2050 4 GB.

|                            | EfficientNet-B0 | **ConvNeXt-Tiny** ⭐ |
| -------------------------- | --------------: | -------------------: |
| Test accuracy (top-1)      |           90.7% |            **91.4%** |
| Test top-5                 |           97.6% |            **98.3%** |
| Test macro-F1              |           0.906 |            **0.914** |
| Validate macro-F1 tốt nhất |           0.915 |            **0.927** |
| Ảnh Test đoán sai          |             470 |              **431** |
| Epoch / thời gian train    |   30 / ~43 phút |        20 / ~54 phút |
| lr / batch                 |       5e-4 / 32 |            2e-4 / 32 |
| Dung lượng `best.pt`       |           16 MB |               111 MB |

_Mốc tham khảo: CLIP linear probe (`../Data/runs/baseline_clip.json`) đạt 85.9% trên một tập Test 4,881 ảnh khác. Hai tập Test khác nhau nên chỉ so sánh tương đối._

**Về từng món** (theo ConvNeXt-Tiny):

- ConvNeXt tốt hơn EfficientNet ở 21/30 món.
- Món tốt nhất: Bún đậu mắm tôm và Xôi xéo (F1 0.99), Bánh mì (0.98).
- Món yếu nhất: **Bánh canh (0.80), Hủ tiếu (0.82), Phở (0.83)**, do các món nước sợi trông gần giống nhau. Sau đó là Bánh đúc (0.85) và Bánh bột lọc (0.86).

**Quan sát:**

- Một số ảnh Test bị đoán sai rất tự tin thực ra là **ảnh Test bị gán sai nhãn**. Ví dụ `Test/Banh bot loc/280.jpg` là đĩa cá kèm rau sống. Danh sách nằm ở `runs/*/test_errors.csv`.
- Xác suất dự đoán hiếm khi vượt 95% vì đã dùng label smoothing; mức 75–90% đã là khá tự tin.

**Đề xuất:** dùng **ConvNeXt-Tiny** cho demo và báo cáo, giữ EfficientNet-B0 làm baseline nhẹ, phù hợp khi chạy trên CPU.

## 3. Recommender hiện tại (baseline M0 + M5)

Recommender theo hướng content-based dựa trên metadata món, không cần dữ liệu đánh giá của người dùng. Phần lọc và chấm điểm theo ngữ cảnh chính là **M5**; phần kết hợp 2 điểm là bản **M6** chưa hoàn chỉnh.

- **Lọc cứng:** ăn chay, dị ứng, ngân sách (`gia_min_vnd`).
- **Điểm** = 0.6 × độ giống món vừa nhận diện + 0.4 × mức khớp ngữ cảnh (thời tiết, bữa, vùng).
- **Độ giống** là tổng có trọng số của Jaccard trên vị, nguyên liệu, đạm, tinh bột, cộng điểm khi cùng loại món hoặc cùng vùng. Đạm và tinh bột **được code tự tách từ `nguyen_lieu_chinh`**, không nhập tay.
- **Đa dạng:** mỗi `loai_mon` có tối đa 2 món trong kết quả.
- **Món chưa chắc:** khi model không chắc (top-1 < 50%), dùng top-3 ứng viên có trọng số theo xác suất.
- Mỗi gợi ý kèm **lý do**, ví dụ "cùng vị chua, hợp trời mưa, trong ngân sách".

### `dishes.csv`: việc của nhóm

Quy định chi tiết ở `recommend/DISHES_SCHEMA.md`. Những thay đổi theo feedback ngày 2026-11-01:

- `loai_mon` có thêm nhóm **Ăn vặt-Khác** và được xếp **theo cách ăn, không theo tên món**. Ví dụ Bánh canh → Món nước, Bánh xèo → Bánh. Cả 30 món đã được điền sẵn.
- Cột nguồn được tách thành `nguon_calo` và `nguon_gia`, thêm cột `ngay_thu_thap`.
- `vung_mien` ghi theo xuất xứ của món; không rõ xuất xứ thì ghi Toàn quốc.
- Bỏ cột `tinh_bot` và `protein_chinh`.
- `nguyen_lieu_chinh` ghi 3–6 nguyên liệu, **chỉ chọn từ `recommend/nguyen_lieu.csv`**. Thiếu nguyên liệu nào thì thêm dòng vào file đó.
- Validator tự suy chất dị ứng từ nguyên liệu và báo lỗi nếu cột `di_ung` ghi thiếu. Ví dụ món có tôm, cua, cá, mực hoặc mắm thì phải ghi "hải sản".

### Kiểm tra `dishes.csv` (2026-11-02)

**Đạt:**

- `validate_dishes.py dishes.csv` báo **KHÔNG CÓ LỖI**: đủ 30 món, đúng giá trị cho phép, dị ứng khớp với nguyên liệu.
- **47/49 link nguồn** mở được. Kiểm tra ngẫu nhiên 9 link thì cả 9 đúng chủ đề món ăn.
- Còn 2 link `vinpearl.com` (Bánh chưng, Bánh pía) trả về lỗi 403. Có thể trang chỉ chặn truy cập tự động, cần mở bằng trình duyệt để kiểm tra.

**Phân bố giá trị:**

| Cột         | Phân bố                                                          |
| ----------- | ---------------------------------------------------------------- |
| `vung_mien` | Nam 9, Bắc 8, Trung 8, Toàn quốc 5                               |
| `an_chay`   | có phiên bản chay 21, không 9 (không món nào chay hoàn toàn)     |
| `thoi_tiet` | mọi thời tiết 17, lạnh 9, mưa 6, nóng 3                          |
| `vi_chinh`  | mặn 21, béo 11, đậm đà 10, ngọt 9, thanh 6, cay 3, chua 3        |
| `di_ung`    | hải sản 16, không 10, trứng 5, đậu phộng 3, gluten 2, đậu nành 2 |
| `calo_kcal` | 125–875, trung vị 408                                            |

**Cần nhóm kiểm chứng** (cột `nguoi_nhap` ghi "Claude" ở cả 30 dòng, tức dữ liệu do AI soạn):

- **Bánh khọt 875 kcal** cao gấp khoảng 2 lần các món khác. Nguồn là một trang công thức, nhiều khả năng là calo của cả mẻ bánh chứ không phải 1 phần.
- **Cá kho tộ (180 kcal) và Canh chua (125 kcal)** tính riêng món, không kèm cơm, nên không so trực tiếp được với các món ăn no như phở hay cơm tấm.
- **Cháo lòng** có giá 22.000–22.000đ: chỉ một mức giá, lấy từ một bài viết về ăn 1 đô ở Sài Gòn. Nên lấy thêm nguồn.
- **"mặn" có ở 21/30 món và "mọi thời tiết" ở 17/30 món**, nên hai giá trị này gần như không giúp phân biệt món. Nên chỉ ghi "mặn" khi đó thật sự là vị nổi bật, và chỉ ghi thời tiết cụ thể khi món hợp hẳn với thời tiết đó.
- Sau khi kiểm chứng, đổi `nguoi_nhap` thành tên người đã kiểm tra.

### Demo end-to-end (ConvNeXt-Tiny + `dishes.csv`)

| Ảnh Test | Nhận diện                        | Ngữ cảnh                  | Top gợi ý                                                |
| -------- | -------------------------------- | ------------------------- | -------------------------------------------------------- |
| Phở      | **Hủ tiếu 82%** (nhầm)           | mưa, bữa sáng             | Bánh bèo, Mì Quảng, Phở, Cơm tấm, Bánh khọt              |
| Bún riêu | Bún riêu 81%                     | ăn chay, ngân sách 30k    | Bún đậu mắm tôm, Bánh cuốn, Bánh canh, Gỏi cuốn, Xôi xéo |
| Cơm tấm  | Cơm tấm 89%                      | dị ứng hải sản, trời nóng | Bún thịt nướng, Bánh tét, Bánh pía, Xôi xéo, Bánh mì     |
| Bánh xèo | Bánh xèo 35% (< 50%, dùng top-3) | miền Bắc, bữa tối         | Bún đậu mắm tôm, Cháo lòng, Bánh canh, Bánh giò, Bánh mì |

**Nhận xét:**

- Các bộ lọc cứng đều đúng:
  - kịch bản ăn chay chỉ còn món có phiên bản chay;
  - kịch bản dị ứng hải sản không còn món nào có tôm, cá hay mắm;
  - giá tối thiểu của mọi món gợi ý đều nằm trong ngân sách.
- Ảnh Phở bị nhận thành Hủ tiếu, đúng nhóm món nước sợi mà model yếu nhất. Recommender vẫn gợi ý được Phở vì món này giống Hủ tiếu.
- Độ giống đang thiên về món "cùng có heo". Ví dụ ăn Cơm tấm thì được gợi ý Bánh pía (lý do: cùng có trứng). Có thể chỉnh lại trọng số sau khi nhóm kiểm chứng xong cột `vi_chinh`.

## 4. Việc tiếp theo

### Đã xong

- [x] Nhóm điền `dishes.csv` và lưu vào `recommend/dishes.csv` (2026-11-02).
- [x] `validate_dishes.py dishes.csv` báo `KHÔNG CÓ LỖI`.
- [x] Demo end-to-end trên 4 kịch bản (xem mục 3).
- [x] Sửa hiển thị trong recommender: "món phổ biến toàn quốc" thay cho "món miền Toàn quốc"; giá chỉ có một mức thì hiện 1 số.

### Ưu tiên cao

- [ ] **Kiểm chứng số liệu trong `dishes.csv`** theo danh sách "Cần nhóm kiểm chứng" ở mục 3: calo Bánh khọt, cách tính calo của món ăn kèm cơm, giá Cháo lòng, 2 link vinpearl, cách dùng "mặn" và "mọi thời tiết". Sau đó chạy lại validator.
- [ ] Chốt 2 quy ước về dị ứng: hiện **cá và mắm đang được tính là hải sản**; "mì" không bị tính là gluten.
- [ ] Đổi checkpoint mặc định trong `predict.py` và `predict_and_recommend.py` sang `runs/convnext_tiny/best.pt`. Hiện phải tự thêm `--ckpt`.
- [ ] Chạy lại demo sau khi sửa `dishes.csv`, lưu output làm ví dụ cho báo cáo.

### Các thành phần giải pháp (theo thứ tự nên làm)

1. [ ] **Khảo sát người dùng** (làm ngay, vì cần vài ngày chờ phản hồi):
   - Soạn Google Form gồm hồ sơ ngắn (vùng, ăn chay, dị ứng, ngân sách, bữa hay ăn) và phần chấm 30 món theo thang 1–5, cho phép chọn "chưa ăn bao giờ".
   - Mục tiêu 50–100 người trả lời. Xuất ra `users.csv` và `ratings.csv`.
2. [ ] **M1 kNN trên embedding ảnh**, dùng `cleaning/clip_emb.npy`:
   - Chỉ lấy các ảnh có `keep = True`.
   - Ảnh truy vấn → top-k ảnh gần nhất trong Train → bỏ phiếu ra món.
   - Hồ sơ người dùng = trung bình embedding các ảnh họ đã chụp.
3. [ ] **Đo CLIP linear probe trên Test 5,040 ảnh**, dùng chính `clip_emb.npy`, để bảng nhận diện có đủ CLIP, EfficientNet và ConvNeXt trên cùng tập Test.
4. [ ] **Khung đánh giá recommender**:
   - Chia `ratings.csv` thành phần train và phần giữ lại để test.
   - Chỉ số: Precision@5, Recall@5, NDCG@5, độ phủ món, tỉ lệ gợi ý vi phạm bộ lọc (phải bằng 0).
   - So sánh M0, M1–M6.
5. [ ] **M3 Item-based CF** (cosine giữa các món trên ma trận đánh giá) và **M4 Matrix Factorization** (SVD/ALS, hoặc tự viết bằng numpy hay PyTorch nếu không cài thêm thư viện).
6. [ ] **M2 LR/LightGBM**: đặc trưng ghép từ người dùng × món, nhãn thích (≥ 4 sao) hay không. Cần cài `lightgbm`.
7. [ ] **M6 Hybrid thích ứng**: score = w_nd × nội dung + w_bc × bối cảnh + w_st × sở thích, với w_st tăng theo số đánh giá của người dùng. Người dùng mới (cold-start) thì dựa vào M0/M1 + M5.
8. [ ] **LLM**:
   - Chọn API hay model local.
   - Câu hỏi tự nhiên → `Context` dạng JSON, ví dụ "trời mưa muốn ăn gì nóng dưới 40k".
   - Viết lại lý do từ kết quả recommender; không cho LLM tự bịa thông tin món.
   - Giữ lý do theo mẫu làm phương án dự phòng.
9. [ ] **Tự suy bữa từ giờ hiện tại** cho M5, nếu người dùng không nhập.

### Báo cáo

- [ ] Cập nhật phần "Kết quả" trong `cleaning/README.md`: đang ghi số trước review tay (24,697 ảnh), số đúng là 24,564.
- [ ] Viết báo cáo theo template ACL trong `../báo cáo/`. Tư liệu có sẵn:
  - Bảng clean dữ liệu và leakage, mục 1 ở trên.
  - `runs/*/confusion_matrix.png`, `training_curves.png`, `test_report.csv`.
  - Phân tích lỗi từ `test_errors.csv`: nhầm giữa các món nước và ảnh Test bị gán sai nhãn.
  - Ví dụ gợi ý của recommender, sau khi có `dishes.csv`.

### Tùy chọn (nếu còn thời gian)

- [ ] Kiểm định McNemar giữa 2 model, để biết chênh lệch 0.8 điểm % có ý nghĩa thống kê hay không.
- [ ] Review tiếp 834 ảnh Train/Val còn cờ rồi train lại.
- [ ] Viết `train/check_env.py` để tự kiểm tra GPU, RAM và ổ đĩa trước khi train.

## 5. Cách chạy nhanh

Chạy từ thư mục `data-ag`, trong PowerShell:

```powershell
$env:PYTHONIOENCODING = "utf-8"

# Nhận diện ảnh bất kỳ (không cần dishes.csv)
cd recommend
..\.venv\Scripts\python.exe predict.py "D:\anh\pho.jpg" --ckpt ..\runs\convnext_tiny\best.pt
..\.venv\Scripts\python.exe predict.py ..\kaggle_upload\Test --sample 1 --seed 7 --ckpt ..\runs\convnext_tiny\best.pt --sheet ket_qua.jpg

# Kiểm tra dishes.csv, chạy test recommender
..\.venv\Scripts\python.exe validate_dishes.py dishes.csv
..\.venv\Scripts\python.exe test_recommend.py

# Demo đầy đủ: ảnh -> gợi ý (cần dishes.csv)
..\.venv\Scripts\python.exe predict_and_recommend.py anh.jpg --ckpt ..\runs\convnext_tiny\best.pt --thoi-tiet mưa --bua sáng --ngan-sach 50000

# Train lại (tắt Chrome/Edge trước; RAM trống nên ≥ 4 GB)
cd ..\train
..\.venv\Scripts\python.exe train_local.py --model convnext_tiny --epochs 20 --batch 32 --lr 2e-4   # thêm --resume nếu bị ngắt
```

## 6. Cấu trúc thư mục

| Thư mục / file              | Nội dung                                                                                                                                                                         |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Images/`                   | Ảnh gốc, **không sửa**                                                                                                                                                           |
| `Images_clean/`             | Ảnh sau clean, kích thước gốc                                                                                                                                                    |
| `kaggle_upload/` (+ `.zip`) | Ảnh sau clean, cạnh ngắn 384px, dùng để train                                                                                                                                    |
| `quarantine/`               | Ảnh bị loại, để tra cứu                                                                                                                                                          |
| `cleaning/`                 | Pipeline clean `00`–`09`, `manifest.csv`, `review.html`, `PLAN.md`, `README.md`                                                                                                  |
| `benchmark/`                | Benchmark chung cho M0–M6: `README.md` (quy chế), `interface.py`, `evaluate.py`, `build_data.py`, `data/public` (phát cho nhóm), `data/private` (đáp án test, chỉ nhóm trưởng giữ), `submissions/`, `results/` |
| `train/train_local.py`      | Script train local                                                                                                                                                               |
| `runs/<model>/`             | `best.pt`, `last.pt`, `metrics.json`, `log.csv`, `test_report.csv`, `test_errors.csv`, biểu đồ                                                                                   |
| `recommend/`                | `classifier.py`, `recommender.py`, `validate_dishes.py`, `nguyen_lieu.csv`, `dishes_template.csv`, `DISHES_SCHEMA.md`, `samples/`, các script `predict*.py`, `test_recommend.py` |

## 7. Nhật ký

| Ngày       | Việc đã làm                                                                                                                                                                                                                                                                                                                                          |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-10-31 | Lập plan clean và chỉnh plan theo feedback (giữ Test, `exif_transpose`, tính Laplacian sau khi resize). Chạy pipeline `00`–`06`. Làm trang `review.html`. Review tay 213 ảnh (133 loại, 80 giữ), chạy lại `05`, `06`, `08`. Đóng gói `kaggle_upload`.                                                                                                |
| 2026-11-01 | Bỏ hướng Kaggle, chuyển sang train local. Kiểm tra điều kiện cần và đủ trên máy. Viết `train_local.py`, chạy smoke test, train EfficientNet-B0 (90.7%). Viết classifier, recommender, validator, test và `predict.py`. Sinh bộ khung `dishes.csv`, rồi sửa schema theo feedback (loại món, nguồn, nguyên liệu, dị ứng). Train ConvNeXt-Tiny (91.4%). |
| 2026-11-02 | Tạo file tiến độ này. Nhóm bổ sung `recommend/dishes.csv`, validator báo 0 lỗi. Kiểm tra link nguồn (47/49 mở được) và phân bố giá trị. Chạy demo end-to-end 4 kịch bản với ConvNeXt-Tiny. Sửa 2 lỗi hiển thị trong recommender. Đối chiếu tiến độ với giải pháp (Nhận diện, M1–M6, LLM): thiếu dữ liệu người dùng là điểm nghẽn chính. Dựng `benchmark/`: gói dữ liệu chung (giả lập 150 người dùng, cùng định dạng với khảo sát), `interface.py`, `evaluate.py` (NDCG@5 trên 3 nhóm truy vấn warm/cold/scenario, CI 95%, kiểm tra vi phạm), 3 baseline; dev: phổ biến 0.424, M0 0.396, ngẫu nhiên 0.254. Thêm `HUONG_DAN_TRAIN.md`, `requirements.txt` và `quick_eval()` vào gói thành viên.                                                                                                                     |
| 2026-12-21 | Cào Cookpad (3.342 công thức, 160 người có từ 3 món, 940 lượt), thay dữ liệu giả lập trong benchmark. Dev: M4 (nhóm trưởng) 0.373, phổ biến 0.363, chưa model nào hơn phổ biến có ý nghĩa thống kê. Tạo Google Form khảo sát (`survey/`), đang thu câu trả lời. |
| 2026-12-22 | Thu khảo sát: 51 câu trả lời, loại 6 người chấm mọi món cùng 1 điểm, còn 45 (1.278 lượt chấm, 180 tình huống). Dựng lại benchmark từ khảo sát thay Cookpad (Cookpad sao lưu ở `backup_cookpad_2026-12-22/`). Dev: M4 (nhóm trưởng) 0.657, phổ biến 0.656, M2 0.653; chưa model nào hơn phổ biến có ý nghĩa thống kê (M4 − phổ biến = +0.001, CI [−0.039; +0.039]). Chạy lại M2 (Chí Nhân, từ nhánh `chinhan_m2`), M3 (Trí), M4 (Hải) trên dữ liệu khảo sát và cập nhật mô tả: M2 0.720, hơn phổ biến có ý nghĩa (+0.064 [+0.011; +0.117]); M3 0.637, M4 0.656. Ở M3 và M4, tổ hợp tham số tốt nhất trên dev là bản không cá nhân hóa (M3 min_common = 40: 0.679; M4 chỉ bias: 0.684); tham số mặc định chưa đổi, chờ tác giả. |
| 2026-12-22 | Merge nhánh `thanhnhan_m1` (M1 cosine 30×30 trên `dish_emb`; bản kNN ảnh cũ giữ thành `ModelAnh`), chạy lại M1, ablation và toàn bộ bảng xếp hạng trên dữ liệu khảo sát. M1 0.551, thấp hơn phổ biến có ý nghĩa (−0.106 [−0.158; −0.056]); `ModelAnh` 0.632; tín hiệu ảnh vẫn không có ích (−0.002 [−0.032; +0.026]). |

## 8. Sự cố đã gặp và cách xử lý (ghi lại cho báo cáo)

| Sự cố                                               | Nguyên nhân                                                        | Cách xử lý                                                                                         |
| --------------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| OpenBLAS báo lỗi cấp phát bộ nhớ khi chạy song song | Mỗi worker mở nhiều luồng BLAS                                     | `OPENBLAS_NUM_THREADS=1`, giới hạn 4 worker                                                        |
| Ảnh MPO không qua bước kiểm tra JPEG                | File JPEG chứa nhiều frame                                         | Encode lại khi `n_frames > 1`                                                                      |
| Lần smoke test đầu treo hơn 10 phút ở bước Test     | Worker của Train/Val chưa đóng, cộng thêm worker Test, làm hết RAM | Đóng các loader cũ trước khi đánh giá Test, eval chỉ dùng 2 worker, import nặng đặt trong `main()` |
| Batch 64 chạy chậm hoặc OOM                         | Desktop chiếm sẵn khoảng 1.3 GB trong 4 GB VRAM                    | Batch 32, tắt trình duyệt trước khi train                                                          |
| Ổ C: gần đầy                                        | Pretrained weights tải về `C:\Users\...\.cache`                    | Đặt `HF_HOME`/`TORCH_HOME` sang `data-ag/.cache`                                                   |
| Chữ tiếng Việt lỗi trên lưới ảnh                    | Font mặc định của Pillow không có dấu                              | Dùng font Arial; thay ký hiệu ✔/✘ bằng chữ ĐÚNG/SAI                                                |
