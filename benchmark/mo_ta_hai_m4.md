# M4: Matrix Factorization (ALS có bias). Người thực hiện: Hải

**Ý tưởng.** Mỗi người dùng và mỗi món được biểu diễn bằng một vector ẩn ngắn (f chiều); sao dự đoán = trung bình chung + bias người dùng + bias món + tích vô hướng hai vector. Cách này học được các "gu" chung (ví dụ nhóm món nước, nhóm món ăn vặt) từ ma trận thưa, rồi dùng để điền các ô người dùng chưa chấm.

**Đầu vào.** Chỉ dùng `ratings_train` (40 người dùng, 1,002 đánh giá, thang 1–5, khảo sát Google Form) từ `data.ratings`, xếp thành ma trận người dùng × 30 món (thứ tự `data.labels` = dish_id 1–30); ô chưa chấm bị bỏ qua khi học. Không dùng test, không tự chia lại dữ liệu.

**Cách tính điểm.** ALS luân phiên: cố định vector món rồi giải hồi quy ridge cho từng người dùng, sau đó làm ngược lại, 20 vòng, khởi tạo ngẫu nhiên có seed 0. Điểm của món cho một người dùng là số sao dự đoán. Người dùng mới (chưa có đánh giá) có vector ẩn bằng 0 nên điểm chỉ còn trung bình chung + bias món, tức là xếp theo độ phổ biến.

**Tham số và lý do chọn.** Thử số vector ẩn f ∈ {5, 10, 20} và regularization λ ∈ {2, 5, 10} trên dev (NDCG@5, trung bình 3 nhóm truy vấn):

| f \ λ | 2     | 5         | 10    |
| ----- | ----- | --------- | ----- |
| 5     | 0.531 | 0.663     | 0.684 |
| 10    | 0.609 | **0.656** | 0.684 |
| 20    | 0.645 | 0.657     | 0.684 |

Tham số mặc định **f = 10, λ = 5** được chọn từ lần thử trên dữ liệu giả lập. λ = 10 làm mọi vector ẩn co về 0, kết quả giống nhau với mọi f và chính là mô hình chỉ có bias. Trên dữ liệu khảo sát, mô hình chỉ có bias đạt điểm cao nhất (0.684), cao hơn f = 10, λ = 5 (0.656): phần vector ẩn đang làm giảm điểm, có thể do train chỉ có 40 người. λ = 2 thấp nhất, phù hợp với nhận định dễ quá khớp. Tác giả cần quyết định có đổi tham số mặc định hay không.

**Kết quả (dev, dữ liệu khảo sát, 45 người).** NDCG@5 = 0.656 [CI 95%: 0.563–0.750], Precision@5 = 0.353, Hit@5 = 0.922. Theo nhóm: người dùng cũ 0.760, người dùng mới 0.728, tình huống 0.479. Baseline phổ biến đạt 0.656, M0 đạt 0.402. So ghép cặp, M4 − phổ biến = −0.001 [CI 95%: −0.040; +0.037]. Nhận xét: M4 ngang baseline phổ biến; với người dùng mới M4 chỉ là xếp theo độ phổ biến nên không hơn baseline. Mô hình chỉ có bias đạt 0.684, cao hơn bản có vector ẩn, nên trên dữ liệu khảo sát chưa thấy lợi ích của phần vector ẩn; dev chỉ có 9 truy vấn người dùng cũ, 2 người dùng mới và 40 tình huống nên chênh lệch còn nhiễu. Hạn chế: train chỉ có 40 người; M4 bỏ qua ngữ cảnh (thời tiết, bữa, ngân sách).
