**M3 Item-based Collaborative Filtering, tương đồng Pearson.** Người thực hiện: Trí.

**1. Ý tưởng.** Hai món được xem là giống nhau nếu cùng một người thường chấm cả hai cao hơn (hoặc thấp hơn) mức trung bình của từng món. Người dùng được gợi ý những món giống các món họ đã chấm cao. Chỉ có 30 món nên ma trận tương đồng món–món nhỏ (30 × 30) và có nhiều người chấm chung để ước lượng.

**2. Đầu vào.** Ma trận người dùng × món dựng từ `ratings_train` (132 người, 30 món, 2,235 đánh giá thang 1–5); ô chưa chấm để trống, không điền 0. Phương pháp không dùng metadata, ảnh hay ngữ cảnh.

**3. Cách tính điểm.** Tương đồng sim(i, j) là hệ số Pearson giữa món i và j trên những người đã chấm cả hai. Điểm của món i cho người dùng u:

score(u, i) = TB(i) + Σ sim(i, j) · (r(u, j) − TB(j)) / Σ sim(i, j)

trong đó TB là điểm trung bình của món, j là tối đa k món giống i nhất mà u đã chấm và có sim > 0. Người dùng mới, hoặc món không có láng giềng phù hợp, nhận điểm TB(i). Khi gợi ý, các món vi phạm chế độ chay, dị ứng, ngân sách và món đã chấm bị loại.

**4. Tham số và lý do chọn.** Thử 48 tổ hợp trên dev: k ∈ {3, 5, 10, 20}, hệ số co shrink ∈ {0, 10, 25, 50} (sim · n / (n + shrink), n là số người chấm chung) và ngưỡng số người chấm chung tối thiểu min_common ∈ {5, 30, 40}.

| k (shrink = 0, min_common = 5) | NDCG@5 | Người dùng cũ | Người dùng mới | Tình huống |
|---:|---:|---:|---:|---:|
| 3 | 0.448 | 0.489 | 0.468 | 0.387 |
| 5 | 0.481 | 0.554 | 0.468 | 0.421 |
| **10** | **0.482** | **0.561** | **0.468** | **0.415** |
| 20 | 0.482 | 0.561 | 0.468 | 0.415 |

Chọn **k = 10, shrink = 0, min_common = 5**. Từ k = 5 trở lên kết quả gần như không đổi. Shrink không cải thiện đáng kể (tổ hợp cao nhất, k = 5 và shrink = 10, chỉ hơn 0.0003). Mọi cặp món đều có từ 23 người chấm chung trở lên, nên min_common = 5 không lọc cặp nào; ngưỡng 30 hoặc 40 làm điểm giảm nhẹ ở hầu hết trường hợp k ≥ 5.

**5. Kết quả và nhận xét** (tập dev chung, **dữ liệu người dùng giả lập**):

| Nhóm truy vấn | Precision@5 | NDCG@5 | Hit@5 | NDCG@5 của baseline phổ biến |
|---|---:|---:|---:|---:|
| Chung | 0.253 | 0.482 | 0.808 | 0.424 |
| Người dùng cũ | 0.272 | 0.561 | 0.880 | 0.522 |
| Người dùng mới | 0.444 | 0.468 | 0.889 | 0.457 |
| Tình huống | 0.238 | 0.415 | 0.791 | 0.295 |

M3 cao hơn baseline phổ biến ở cả ba nhóm, nhưng khoảng tin cậy 95% của điểm chung còn chồng nhau (M3: 0.417–0.535; phổ biến: 0.358–0.490), nên chưa kết luận được M3 tốt hơn. Nhóm tình huống có NDCG@5 thấp nhất; M3 không dùng thời tiết, bữa hay món vừa chụp. Với người dùng mới, M3 không cá nhân hóa được vì chỉ dựa vào điểm trung bình món. Dev chỉ có 25 người dùng cũ và 9 người dùng mới, và dữ liệu là giả lập, nên các con số này chưa dùng để kết luận về người dùng thật.
