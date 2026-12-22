# M2 – Logistic Regression (Content-based)

**Người thực hiện:** Chí Nhân

## 1. Ý tưởng

M2 học xác suất một người dùng thích một món ăn dựa trên hồ sơ người dùng và nội dung của món. Mỗi cặp (user, dish) được biểu diễn bằng các đặc trưng về vùng miền, chế độ ăn, ngân sách, loại món, vị, nguyên liệu, giá và năng lượng; embedding món được giảm chiều bằng PCA để bổ sung tín hiệu nội dung. Logistic Regression phù hợp với bộ dữ liệu nhỏ và số lượng món cố định (30 món), đồng thời dự đoán được cho người dùng mới thông qua hồ sơ của họ.

## 2. Đầu vào

- `data.ratings`: 1.002 lượt chấm dùng để học (40 người, thang 1–5, khảo sát Google Form); mỗi dòng là một mẫu (user, dish).
- `data.users`: hồ sơ 45 người dùng gồm vùng, ăn chay, dị ứng và ngân sách.
- `data.dishes`: metadata của 30 món, gồm vùng miền, tỉnh/thành gốc, loại món, vị chính, nguyên liệu chính, giá, calo, bữa ăn, thời tiết và thông tin ăn chay/dị ứng.
- `data.dish_emb`: embedding 30 × 512 của món; PCA giảm còn 12 thành phần.
- Nhãn: `1` nếu `rating >= 4`, ngược lại `0` (54% mẫu có nhãn 1).

## 3. Cách tính điểm

Các đặc trưng phân loại được mã hóa bằng `DictVectorizer`; các đặc trưng được chuẩn hóa bằng `StandardScaler(with_mean=False)`. Mô hình Logistic Regression học từ các cặp (user, dish) và trả xác suất lớp 1 cho từng món. Đặc trưng chéo gồm món cùng vùng với người dùng, tỷ lệ giá/ngân sách, món nằm trong ngân sách và tương tác giữa hồ sơ ăn chay với món có phiên bản chay.

Hàm `score(user_id)` trả về mảng 30 xác suất theo đúng thứ tự `data.labels`. Với người dùng mới, mô hình vẫn sử dụng được vùng, chế độ ăn, dị ứng và ngân sách trong `data.users`; nếu không thể huấn luyện do dữ liệu chỉ có một lớp, model dự phòng bằng độ phổ biến của món. Khi gợi ý, `recommend()` chỉ xếp hạng các món được `data.allowed(query)` cho phép.

## 4. Tham số và lý do chọn

Đã thử `C ∈ {0.01, 0.1, 1, 10}` và `n_components ∈ {4, 8, 12, 16, 20}` trên dev. Cấu hình chọn: **C = 0.1, n_components = 12**, `random_state = 0`, `max_iter = 1000`, `class_weight = "balanced"`. Cấu hình này được chọn từ lần thử trên dữ liệu giả lập và trên dữ liệu khảo sát vẫn đạt điểm cao nhất (0.720, bằng n_components = 8). Bảng đầy đủ được lưu tại `results/chinhan_m2/tuning_dev.csv`.

| C (n_components = 12) | NDCG@5 |
|---:|---:|
| 0.01 | 0.707 |
| **0.1** | **0.720** |
| 1 | 0.711 |
| 10 | 0.719 |

| n_components (C = 0.1) | 4 | 8 | 12 | 16 | 20 |
|---|---:|---:|---:|---:|---:|
| NDCG@5 | 0.712 | 0.720 | **0.720** | 0.712 | 0.712 |

## 5. Kết quả và nhận xét

Trên tập dev chung (dữ liệu **khảo sát**, 45 người), M2 đạt **NDCG@5 = 0.720** [CI 95%: 0.651–0.788], **Precision@5 = 0.361**, **Hit@5 = 0.922**. Theo nhóm truy vấn, NDCG@5 lần lượt là warm = 0.825, cold = 0.804 và scenario = 0.531. Tỷ lệ vi phạm ràng buộc bằng 0%. Baseline phổ biến đạt 0.656, M0 0.402, ngẫu nhiên 0.360. So ghép cặp trên cùng truy vấn, M2 − phổ biến = +0.064 [CI 95%: +0.011; +0.117], nên M2 tốt hơn baseline phổ biến có ý nghĩa thống kê trên dev. Tuy vậy, dev chỉ có 9 truy vấn người dùng cũ, 2 truy vấn người dùng mới và 40 tình huống, nên điểm từng nhóm (nhất là người dùng mới) còn rất nhiễu. Nhóm scenario vẫn là điểm yếu do M2 cơ bản không học ngữ cảnh.
