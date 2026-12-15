# Bảng xếp hạng: dev

- Dữ liệu: **GIẢ LẬP**, dựng ngày 2026-11-02, 150 người dùng.
- Số truy vấn: người dùng cũ 25, người dùng mới 9, tình huống 148.
- **Điểm** = trung bình NDCG@5 của 3 nhóm truy vấn (mỗi nhóm nặng như nhau).
- Hai model có **CI 95% chồng nhau** thì chưa thể kết luận model nào tốt hơn.
- **Vi phạm** phải là 0%: gợi ý món trái chế độ chay, dị ứng hoặc vượt ngân sách.

> ⚠️ Dữ liệu người dùng là **giả lập**, chỉ dùng để phát triển và kiểm tra code. Không dùng kết quả này để kết luận trong báo cáo.

| Hạng | File | Model | Tác giả | Điểm (NDCG@5) | CI 95% | NDCG người dùng cũ | NDCG người dùng mới | NDCG tình huống | P@5 | R@5 | Hit@5 | Độ phủ | Vi phạm | fit (s) | ms/truy vấn | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | thanhnhan_m1.py | M1 kNN trên embedding ảnh | Thành Nhân | 0.490 | 0.421–0.555 | 0.483 | 0.457 | 0.531 | 0.290 | 0.607 | 0.857 | 97% | 0.0% | 0.0 | 2.2 |  |
| 2 | baseline_popular.py | Baseline phổ biến | Nhóm trưởng | 0.424 | 0.358–0.490 | 0.522 | 0.457 | 0.295 | 0.201 | 0.418 | 0.720 | 70% | 0.0% | 0.0 | 1.3 |  |
| 3 | m0_metadata.py | M0+M5 Metadata + ngữ cảnh (hệ thống hiện tại) | Nhóm trưởng | 0.396 | 0.341–0.450 | 0.500 | 0.255 | 0.432 | 0.236 | 0.519 | 0.791 | 100% | 0.0% | 0.0 | 0.2 | thiếu món ở 7 truy vấn |
| 4 | baseline_random.py | Baseline ngẫu nhiên | Nhóm trưởng | 0.254 | 0.204–0.303 | 0.355 | 0.222 | 0.184 | 0.126 | 0.277 | 0.516 | 100% | 0.0% | 0.0 | 1.3 |  |
