**M1 Content-based, cosine 30×30 trên embedding món.** Người thực hiện: Thành Nhân.

1. **Ý tưởng.** Hai món giống nhau khi embedding ảnh trung bình của chúng (CLIP ViT-B/32) nằm gần nhau. Người dùng đã thích món nào thì có xu hướng thích các món giống món đó. Đây là tín hiệu nội dung, không cần dữ liệu của người dùng khác, nên hợp với bài toán chỉ có 30 món và vẫn dùng được cho người dùng mới.

2. **Đầu vào.** `dish_emb` (30 × 512, trung bình embedding ảnh Train mỗi món, đã chuẩn hóa L2) và `ratings_train` (132 người, 2,235 đánh giá). Món "thích" là món có rating ≥ 4, trọng số rating − 3 (4 sao = 1, 5 sao = 2).

3. **Cách tính điểm.**
   - Tính ma trận cosine 30×30 giữa các món, đặt đường chéo bằng 0. Với mỗi món j chỉ giữ `n_neighbors` món giống j nhất, các ô còn lại bằng 0. Tùy chọn `center`: trừ vector trung bình của 30 món trước khi tính cosine.
   - Điểm món j của người dùng u = Σᵢ wᵤᵢ · sim(i, j) / Σᵢ wᵤᵢ, với i chạy trên các món u đã thích.
   - **Người dùng mới** (chưa thích món nào) dùng độ phổ biến: số người chấm ≥ 4 sao, chia cho giá trị lớn nhất.
   - Các món vi phạm chay, dị ứng, ngân sách và món bị loại trừ do `recommend()` lọc sau.

4. **Tham số và lý do chọn.** Thử trên dev (`results/thanhnhan_m1/tuning_dev.csv`):

   | n_neighbors | center | NDCG@5 | P@5 | Hit@5 |
   |---|---|---|---|---|
   | 3 | False | 0.311 | 0.146 | 0.560 |
   | 3 | True | 0.319 | 0.154 | 0.555 |
   | **5** | **False** | **0.330** | **0.157** | **0.588** |
   | 5 | True | 0.304 | 0.153 | 0.555 |
   | 10 | False | 0.307 | 0.134 | 0.495 |
   | 10 | True | 0.317 | 0.153 | 0.555 |
   | 20 | False | 0.289 | 0.126 | 0.456 |
   | 20 | True | 0.320 | 0.148 | 0.560 |
   | 29 | False | 0.311 | 0.135 | 0.517 |
   | 29 | True | 0.318 | 0.153 | 0.550 |

   Chọn `n_neighbors=5`, `center=False` vì cho NDCG@5 cao nhất trên dev. Cần lưu ý toàn bộ 10 cấu hình chỉ nằm trong khoảng 0.29–0.33, nhỏ hơn độ rộng CI (khoảng ±0.07), nên lựa chọn này không có ý nghĩa thống kê. Chỉ chọn trên dev.

5. **Kết quả và nhận xét.** Dev (dữ liệu **giả lập**, 25 người dùng cũ + 9 người dùng mới): NDCG@5 = 0.330 (CI 95% 0.260–0.394), P@5 = 0.157, Hit@5 = 0.588. Theo nhóm NDCG@5: warm 0.288, cold 0.457, scenario 0.243. Vi phạm ràng buộc: 0%.
   - **M1 không vượt baseline phổ biến** (0.424) và cũng thấp hơn M0 metadata (0.396); chỉ hơn baseline ngẫu nhiên (0.254). CI của M1 chồng với các mốc này, nên chưa kết luận được chênh lệch.
   - Nhóm cold (0.457) bằng đúng baseline phổ biến vì người dùng mới được xử lý bằng độ phổ biến, không phải do cosine.
   - Nhóm warm (0.288) thấp hơn baseline phổ biến (0.522): sự giống nhau về ảnh giữa các món không dự đoán tốt sở thích trong dữ liệu giả lập, vốn sinh theo độ phổ biến và ngữ cảnh. Nhóm scenario (0.243) thấp vì M1 không dùng thời tiết, bữa, ngân sách.
   - Hạn chế: chỉ có tín hiệu "giống ảnh", không dùng ngữ cảnh, và dev chỉ có 34 người dùng.

**Phần mở rộng (không thay cho bản chính).** `ModelAnh` trong cùng file là bản kNN ở mức ảnh, có thêm ngữ cảnh và độ phổ biến, đã nộp trước đó. Kết quả ablation: tín hiệu ảnh không cải thiện có ý nghĩa thống kê (M1 − bỏ ảnh = −0.009, CI [−0.036; +0.018]); xem `results/m1/ablation_dev.csv`.

Lệnh tái lập (từ thư mục `benchmark`):
```powershell
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\thanhnhan_m1.py --grid n_neighbors=3,5,10,20,29 --grid center=False,True
# ghi tham số chọn vào __init__, rồi:
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\thanhnhan_m1.py
..\.venv\Scripts\python.exe evaluate.py --only submissions\thanhnhan_m1.py
```
