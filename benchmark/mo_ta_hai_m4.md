# M4: Matrix Factorization (ALS có bias). Người thực hiện: Hải

**Ý tưởng.** Mỗi người dùng và mỗi món được biểu diễn bằng một vector ẩn ngắn (f chiều); sao dự đoán = trung bình chung + bias người dùng + bias món + tích vô hướng hai vector. Cách này học được các "gu" chung (ví dụ nhóm món nước, nhóm món ăn vặt) từ ma trận thưa, rồi dùng để điền các ô người dùng chưa chấm.

**Đầu vào.** Chỉ dùng `ratings_train` (132 người dùng, 2,235 đánh giá, thang 1–5) từ `data.ratings`, xếp thành ma trận người dùng × 30 món (thứ tự `data.labels` = dish_id 1–30); ô chưa chấm bị bỏ qua khi học. Không dùng test, không tự chia lại dữ liệu.

**Cách tính điểm.** ALS luân phiên: cố định vector món rồi giải hồi quy ridge cho từng người dùng, sau đó làm ngược lại, 20 vòng, khởi tạo ngẫu nhiên có seed 0. Điểm của món cho một người dùng là số sao dự đoán. Người dùng mới (chưa có đánh giá) có vector ẩn bằng 0 nên điểm chỉ còn trung bình chung + bias món, tức là xếp theo độ phổ biến.

**Tham số và lý do chọn.** Thử số vector ẩn f ∈ {5, 10, 20} và regularization λ ∈ {2, 5, 10} trên dev (NDCG@5, trung bình 3 nhóm truy vấn):

| f \ λ | 2 | 5 | 10 |
|---|---|---|---|
| 5 | 0.481 | 0.513 | 0.495 |
| 10 | 0.489 | **0.520** | 0.495 |
| 20 | 0.518 | 0.526 | 0.495 |

Chọn **f = 10, λ = 5**. f = 20, λ = 5 cao hơn 0.006 nhưng nằm trong nhiễu của dev (25 người dùng cũ, 9 người dùng mới), nên chọn giá trị nhỏ hơn cho đơn giản và ổn định. λ = 2 dễ quá khớp vì mỗi người chỉ chấm trung bình 17 món. λ = 10 làm mọi vector ẩn co về 0, kết quả giống nhau với mọi f (0.495) và chính là mô hình chỉ có bias.

**Kết quả (dev, dữ liệu giả lập).** NDCG@5 = 0.520 [CI 95%: 0.462–0.572], Precision@5 = 0.297, Hit@5 = 0.874. Theo nhóm: người dùng cũ 0.589, người dùng mới 0.462, tình huống 0.510. Baseline phổ biến đạt 0.424, M0 đạt 0.396. Nhận xét: lợi thế đến từ nhóm người dùng cũ và nhóm tình huống; với người dùng mới M4 chỉ là xếp theo độ phổ biến nên không hơn baseline. Mô hình chỉ có bias đã đạt 0.495, nên phần vector ẩn đóng góp thêm khoảng 0.025, chưa đủ để kết luận vì CI chồng nhau. Hạn chế: dữ liệu là giả lập nên MF có thể chỉ học lại quy tắc sinh dữ liệu; M4 bỏ qua ngữ cảnh (thời tiết, bữa, ngân sách).
