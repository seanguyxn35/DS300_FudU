# Mẫu đoạn mô tả phương pháp (đưa vào chương Methods)

Mỗi phương pháp viết **khoảng nửa trang**, đúng 5 mục dưới đây, rồi nộp cùng file code. Số liệu lấy từ `results\<file>\metrics_dev.csv` và `results\<file>\tuning_dev.csv`.

**Tên phương pháp** (ví dụ: M3 Item-based Collaborative Filtering, tương đồng Pearson). Người thực hiện: ...

1. **Ý tưởng** (2–3 câu): phương pháp dựa vào tín hiệu gì để cho rằng một người dùng sẽ thích một món? Vì sao hợp với bài toán 30 món?
2. **Đầu vào:** liệt kê chính xác dữ liệu đã dùng (ví dụ: ma trận người dùng × món từ `ratings_train`, 132 người, 2,235 đánh giá). Nói rõ ngưỡng "thích" (rating ≥ 4) nếu có.
3. **Cách tính điểm:** công thức hoặc các bước chính, ngắn gọn. Nói rõ **người dùng mới** (chưa có lịch sử) được xử lý thế nào.
4. **Tham số và lý do chọn:** bảng thử tham số (copy từ `tuning_dev.csv`, giữ vài cột chính), nêu giá trị chọn và vì sao. Chỉ chọn trên dev, không dùng test.
5. **Kết quả và nhận xét:** Precision@5, NDCG@5, Hit@5 trên tập dev chung (dữ liệu hiện là **giả lập**, ghi rõ). Một vài câu về nhóm truy vấn mạnh/yếu và hạn chế.

> Lưu ý trung thực: dev chỉ có 9 người dùng cũ + 2 người dùng mới + 40 tình huống, nên chênh lệch nhỏ giữa các phương pháp chưa kết luận được. Nếu phương pháp không tốt hơn baseline phổ biến thì cứ ghi đúng như vậy và giải thích nguyên nhân.
