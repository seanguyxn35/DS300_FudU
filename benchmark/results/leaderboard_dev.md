# Bảng xếp hạng: dev

- Dữ liệu: **khảo sát**, dựng ngày 2026-12-22, 45 người dùng.
- Số truy vấn: người dùng cũ 9, người dùng mới 2, tình huống 40.
- **Điểm** = trung bình NDCG@5 của 3 nhóm truy vấn có dữ liệu (mỗi nhóm nặng như nhau).
- Hai model có **CI 95% chồng nhau** thì chưa thể kết luận model nào tốt hơn.
- **Vi phạm** phải là 0%: gợi ý món trái chế độ chay, dị ứng hoặc vượt ngân sách.

| Hạng | File | Model | Tác giả | Điểm (NDCG@5) | CI 95% | NDCG người dùng cũ | NDCG người dùng mới | NDCG tình huống | P@5 | R@5 | Hit@5 | Độ phủ | Vi phạm | fit (s) | ms/truy vấn | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | chinhan_m2.py | M2 Logistic Regression content-based | Chí Nhân | 0.720 | 0.651–0.788 | 0.825 | 0.803 | 0.531 | 0.361 | 0.609 | 0.922 | 77% | 0.0% | 0.2 | 5.6 | thiếu món ở 1 truy vấn |
| 2 | nhomtruong_m4.py | M4 MF (ALS) | Nhóm trưởng | 0.657 | 0.563–0.752 | 0.760 | 0.728 | 0.483 | 0.357 | 0.602 | 0.922 | 90% | 0.0% | 0.1 | 1.0 | thiếu món ở 1 truy vấn |
| 3 | baseline_popular.py | Baseline phổ biến | Nhóm trưởng | 0.656 | 0.557–0.756 | 0.791 | 0.715 | 0.463 | 0.341 | 0.584 | 0.922 | 77% | 0.0% | 0.0 | 1.1 | thiếu món ở 1 truy vấn |
| 4 | hai_m4.py | M4 Matrix Factorization (ALS) | Hải | 0.656 | 0.563–0.750 | 0.760 | 0.728 | 0.479 | 0.353 | 0.595 | 0.922 | 90% | 0.0% | 0.0 | 1.7 | thiếu món ở 1 truy vấn |
| 5 | nhomtruong_m2.py | M2 Logistic Regression | Nhóm trưởng | 0.653 | 0.593–0.709 | 0.814 | 0.746 | 0.400 | 0.361 | 0.596 | 0.902 | 77% | 0.0% | 0.1 | 3.7 | thiếu món ở 1 truy vấn |
| 6 | tri_m3.py | M3 Item-based CF (Pearson) | Trí | 0.637 | 0.544–0.733 | 0.769 | 0.728 | 0.414 | 0.349 | 0.582 | 0.922 | 83% | 0.0% | 0.0 | 1.1 | thiếu món ở 1 truy vấn |
| 7 | nhomtruong_m3.py | M3 Item-based CF (Pearson) | Nhóm trưởng | 0.624 | 0.525–0.724 | 0.744 | 0.728 | 0.400 | 0.322 | 0.531 | 0.843 | 90% | 0.0% | 0.0 | 1.4 | thiếu món ở 1 truy vấn |
| 8 | nhomtruong_m1.py | M1 Cosine dish_emb | Nhóm trưởng | 0.559 | 0.451–0.665 | 0.655 | 0.691 | 0.331 | 0.278 | 0.445 | 0.667 | 87% | 0.0% | 0.0 | 1.0 | thiếu món ở 1 truy vấn |
| 9 | thanhnhan_m1.py | M1 Cosine 30x30 trên dish_emb | Thành Nhân | 0.551 | 0.454–0.654 | 0.658 | 0.715 | 0.280 | 0.251 | 0.410 | 0.686 | 97% | 0.0% | 0.0 | 1.0 | thiếu món ở 1 truy vấn |
| 10 | m0_metadata.py | M0+M5 Metadata + ngữ cảnh (hệ thống hiện tại) | Nhóm trưởng | 0.402 | 0.327–0.472 | 0.452 | 0.514 | 0.241 | 0.208 | 0.360 | 0.686 | 87% | 0.0% | 0.0 | 0.2 | thiếu món ở 5 truy vấn |
| 11 | baseline_random.py | Baseline ngẫu nhiên | Nhóm trưởng | 0.360 | 0.290–0.431 | 0.558 | 0.313 | 0.208 | 0.204 | 0.338 | 0.608 | 100% | 0.0% | 0.0 | 1.0 | thiếu món ở 1 truy vấn |
