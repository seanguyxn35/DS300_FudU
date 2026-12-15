# Bảng xếp hạng: test

- Dữ liệu: **GIẢ LẬP**, dựng ngày 2026-11-02, 150 người dùng.
- Số truy vấn: người dùng cũ 25, người dùng mới 9, tình huống 152.
- **Điểm** = trung bình NDCG@5 của 3 nhóm truy vấn (mỗi nhóm nặng như nhau).
- Hai model có **CI 95% chồng nhau** thì chưa thể kết luận model nào tốt hơn.
- **Vi phạm** phải là 0%: gợi ý món trái chế độ chay, dị ứng hoặc vượt ngân sách.

> ⚠️ Dữ liệu người dùng là **giả lập**, chỉ dùng để phát triển và kiểm tra code. Không dùng kết quả này để kết luận trong báo cáo.

| Hạng | File | Model | Tác giả | Điểm (NDCG@5) | CI 95% | NDCG người dùng cũ | NDCG người dùng mới | NDCG tình huống | P@5 | R@5 | Hit@5 | Độ phủ | Vi phạm | fit (s) | ms/truy vấn | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | m0_metadata.py | M0+M5 Metadata + ngữ cảnh (hệ thống hiện tại) | Nhóm trưởng | 0.369 | 0.310–0.429 | 0.384 | 0.324 | 0.399 | 0.228 | 0.479 | 0.758 | 100% | 0.0% | 0.0 | 0.2 | thiếu món ở 9 truy vấn |
| 2 | baseline_popular.py | Baseline phổ biến | Nhóm trưởng | 0.319 | 0.264–0.377 | 0.315 | 0.397 | 0.244 | 0.173 | 0.342 | 0.602 | 70% | 0.0% | 0.0 | 0.9 |  |
| 3 | baseline_random.py | Baseline ngẫu nhiên | Nhóm trưởng | 0.241 | 0.194–0.294 | 0.354 | 0.237 | 0.132 | 0.106 | 0.228 | 0.462 | 100% | 0.0% | 0.0 | 1.0 |  |
