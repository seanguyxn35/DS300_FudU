**M3 Item-based Collaborative Filtering, tương đồng Pearson.** Người thực hiện: Trí.

**1. Ý tưởng.** Hai món được xem là giống nhau nếu cùng một người thường chấm cả hai cao hơn (hoặc thấp hơn) mức trung bình của từng món. Người dùng được gợi ý những món giống các món họ đã chấm cao. Chỉ có 30 món nên ma trận tương đồng món–món nhỏ (30 × 30) và có nhiều người chấm chung để ước lượng.

**2. Đầu vào.** Ma trận người dùng × món dựng từ `ratings_train` (40 người, 30 món, 1,002 đánh giá thang 1–5, khảo sát Google Form); ô chưa chấm để trống, không điền 0. Phương pháp không dùng metadata, ảnh hay ngữ cảnh.

**3. Cách tính điểm.** Tương đồng sim(i, j) là hệ số Pearson giữa món i và j trên những người đã chấm cả hai. Điểm của món i cho người dùng u:

score(u, i) = TB(i) + Σ sim(i, j) · (r(u, j) − TB(j)) / Σ sim(i, j)

trong đó TB là điểm trung bình của món, j là tối đa k món giống i nhất mà u đã chấm và có sim > 0. Người dùng mới, hoặc món không có láng giềng phù hợp, nhận điểm TB(i). Khi gợi ý, các món vi phạm chế độ chay, dị ứng, ngân sách và món đã chấm bị loại.

**4. Tham số và lý do chọn.** Thử 48 tổ hợp trên dev: k ∈ {3, 5, 10, 20}, hệ số co shrink ∈ {0, 10, 25, 50} (sim · n / (n + shrink), n là số người chấm chung) và ngưỡng số người chấm chung tối thiểu min_common ∈ {5, 30, 40}.

| k (shrink = 0, min_common = 5) | NDCG@5 | Người dùng cũ | Người dùng mới | Tình huống |
|---:|---:|---:|---:|---:|
| 3 | 0.607 | 0.658 | 0.728 | 0.435 |
| 5 | 0.627 | 0.744 | 0.728 | 0.409 |
| **10** | **0.637** | **0.769** | **0.728** | **0.414** |
| 20 | 0.675 | 0.820 | 0.728 | 0.476 |

Tham số mặc định **k = 10, shrink = 0, min_common = 5** được chọn từ lần thử trên dữ liệu giả lập. Trên dữ liệu khảo sát, shrink gần như không đổi kết quả. Mọi cặp món có từ 16 người chấm chung trở lên (trung vị 29), nên min_common = 5 không lọc cặp nào. Tổ hợp cao nhất là **min_common = 40 (0.679, với mọi k và shrink)**: vì train chỉ có 40 người, không cặp món nào đủ 40 người chấm chung, nên M3 không còn láng giềng và mọi người nhận điểm TB(i). Nói cách khác, trên dữ liệu khảo sát, xếp theo điểm trung bình món (không cá nhân hóa) đang cao hơn phần item-CF; k = 20 cũng tiến gần mức này. Tác giả cần quyết định có đổi tham số mặc định hay không.

**5. Kết quả và nhận xét** (tập dev chung, **dữ liệu khảo sát**, 45 người, tham số mặc định):

| Nhóm truy vấn | Precision@5 | NDCG@5 | Hit@5 | NDCG@5 của baseline phổ biến |
|---|---:|---:|---:|---:|
| Chung | 0.349 | 0.637 | 0.922 | 0.656 |
| Người dùng cũ | 0.622 | 0.769 | 1.000 | 0.791 |
| Người dùng mới | 0.900 | 0.728 | 1.000 | 0.715 |
| Tình huống | 0.260 | 0.414 | 0.900 | 0.463 |

M3 thấp hơn baseline phổ biến ở nhóm người dùng cũ và nhóm tình huống. So ghép cặp trên cùng truy vấn, M3 − phổ biến = −0.019 [CI 95%: −0.062; +0.020], nên chưa kết luận được M3 kém hay hơn baseline (CI điểm chung: M3 0.544–0.733; phổ biến 0.557–0.756). Nhóm tình huống có NDCG@5 thấp nhất; M3 không dùng thời tiết, bữa hay món vừa chụp. Với người dùng mới, M3 không cá nhân hóa được vì chỉ dựa vào điểm trung bình món. Dev chỉ có 9 truy vấn người dùng cũ, 2 người dùng mới và 40 tình huống, nên các con số còn rất nhiễu.
