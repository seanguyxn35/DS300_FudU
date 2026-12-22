# M2 – Logistic Regression (Content-based)

**Người thực hiện:** Chí Nhân

## 1. Ý tưởng

M2 học xác suất một người dùng thích một món ăn dựa trên hồ sơ người dùng và nội dung của món. Mỗi cặp (user, dish) được biểu diễn bằng các đặc trưng về vùng miền, chế độ ăn, ngân sách, loại món, vị, nguyên liệu, giá và năng lượng; embedding món được giảm chiều bằng PCA để bổ sung tín hiệu nội dung. Logistic Regression phù hợp với bộ dữ liệu nhỏ và số lượng món cố định (30 món), đồng thời dự đoán được cho người dùng mới thông qua hồ sơ của họ.

## 2. Đầu vào

- `data.ratings`: 2.235 lượt đánh giá dùng để học; mỗi dòng là một mẫu (user, dish).
- `data.users`: hồ sơ 150 người dùng gồm vùng, ăn chay, dị ứng và ngân sách.
- `data.dishes`: metadata của 30 món, gồm vùng miền, tỉnh/thành gốc, loại món, vị chính, nguyên liệu chính, giá, calo, bữa ăn, thời tiết và thông tin ăn chay/dị ứng.
- `data.dish_emb`: embedding 30 × 512 của món; PCA giảm còn 12 thành phần.
- Nhãn: `1` nếu `rating >= 4`, ngược lại `0`.

## 3. Cách tính điểm

Các đặc trưng phân loại được mã hóa bằng `DictVectorizer`; các đặc trưng được chuẩn hóa bằng `StandardScaler(with_mean=False)`. Mô hình Logistic Regression học từ các cặp (user, dish) và trả xác suất lớp 1 cho từng món. Đặc trưng chéo gồm món cùng vùng với người dùng, tỷ lệ giá/ngân sách, món nằm trong ngân sách và tương tác giữa hồ sơ ăn chay với món có phiên bản chay.

Hàm `score(user_id)` trả về mảng 30 xác suất theo đúng thứ tự `data.labels`. Với người dùng mới, mô hình vẫn sử dụng được vùng, chế độ ăn, dị ứng và ngân sách trong `data.users`; nếu không thể huấn luyện do dữ liệu chỉ có một lớp, model dự phòng bằng độ phổ biến của món. Khi gợi ý, `recommend()` chỉ xếp hạng các món được `data.allowed(query)` cho phép.

## 4. Tham số và lý do chọn

Đã thử `C ∈ {0.01, 0.1, 1, 10}` và `n_components ∈ {4, 8, 12, 16, 20}` trên dev. Cấu hình chọn: **C = 0.1, n_components = 12**, `random_state = 0`, `max_iter = 1000`, `class_weight = "balanced"`. Cấu hình 12 thành phần PCA đạt NDCG@5 = 0.4443; cấu hình 20 thành phần đạt 0.4453, chênh lệch chỉ 0.001 nên chọn 12 thành phần để giữ biểu diễn gọn hơn. Bảng đầy đủ được lưu tại `results/chinhan_m2/tuning_dev.csv`.

| C | Số thành phần PCA | NDCG@5 |
|---:|---:|---:|
| 0.01 | 12 | 0.4407 |
| 0.1 | 12 | 0.4443 |
| 0.1 | 20 | 0.4453 |
| 1 | 12 | 0.4431 |
| 10 | 12 | 0.4432 |

## 5. Kết quả và nhận xét

Trên tập dev chung (dữ liệu người dùng hiện tại là **GIẢ LẬP**), M2 đạt **NDCG@5 = 0.4443**, **Precision@5 = 0.2264**, **Hit@5 = 0.7912**. Theo nhóm truy vấn, NDCG@5 lần lượt là warm = 0.5736, cold = 0.4185 và scenario = 0.3409. Tỷ lệ vi phạm ràng buộc bằng 0%; model trả đủ 5 món khi có đủ ứng viên. Điểm tổng hợp có point estimate cao hơn các baseline tham chiếu (Popular 0.424, M0 0.396, Random 0.254), nhưng tập dev nhỏ và dữ liệu giả lập nên chưa thể kết luận khả năng tổng quát hóa; nhóm scenario là điểm yếu do M2 cơ bản không học ngữ cảnh. Chỉ kết quả trên dữ liệu khảo sát thật mới nên dùng làm kết luận trong báo cáo.
