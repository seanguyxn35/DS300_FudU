**M1 Content-based, cosine 30×30 trên embedding món.** Người thực hiện: Thành Nhân.

1. **Ý tưởng.** Hai món giống nhau khi embedding ảnh trung bình của chúng (CLIP ViT-B/32) nằm gần nhau. Người dùng đã thích món nào thì có xu hướng thích các món giống món đó. Đây là tín hiệu nội dung, không cần dữ liệu của người dùng khác, nên hợp với bài toán chỉ có 30 món và vẫn dùng được cho người dùng mới.

2. **Đầu vào.** `dish_emb` (30 × 512, trung bình embedding ảnh Train mỗi món, đã chuẩn hóa L2) và `ratings_train` (40 người, 1,002 đánh giá thang 1–5, khảo sát Google Form). Món "thích" là món có rating ≥ 4, trọng số rating − 3 (4 sao = 1, 5 sao = 2).

3. **Cách tính điểm.**
   - Tính ma trận cosine 30×30 giữa các món, đặt đường chéo bằng 0. Với mỗi món j chỉ giữ `n_neighbors` món giống j nhất, các ô còn lại bằng 0. Tùy chọn `center`: trừ vector trung bình của 30 món trước khi tính cosine.
   - Điểm món j của người dùng u = Σᵢ wᵤᵢ · sim(i, j) / Σᵢ wᵤᵢ, với i chạy trên các món u đã thích.
   - **Người dùng mới** (chưa thích món nào) dùng độ phổ biến: số người chấm ≥ 4 sao, chia cho giá trị lớn nhất.
   - Các món vi phạm chay, dị ứng, ngân sách và món bị loại trừ do `recommend()` lọc sau.

4. **Tham số và lý do chọn.** Thử trên dev (`results/thanhnhan_m1/tuning_dev.csv`):

   | n_neighbors | center | NDCG@5 | P@5 | Hit@5 |
   |---|---|---|---|---|
   | 3 | False | 0.605 | 0.314 | 0.824 |
   | 3 | True | 0.608 | 0.294 | 0.765 |
   | **5** | **False** | **0.551** | **0.251** | **0.686** |
   | 5 | True | 0.578 | 0.275 | 0.706 |
   | 10 | False | 0.551 | 0.224 | 0.627 |
   | 10 | True | 0.603 | 0.282 | 0.706 |
   | 20 | False | 0.534 | 0.220 | 0.549 |
   | 20 | True | 0.581 | 0.263 | 0.725 |
   | 29 | False | 0.509 | 0.200 | 0.510 |
   | 29 | True | 0.588 | 0.271 | 0.804 |

   Tham số mặc định `n_neighbors=5`, `center=False` được chọn từ lần thử trên dữ liệu giả lập (khi đó cao nhất, 0.330). Trên dữ liệu khảo sát, cấu hình cao nhất là `n_neighbors=3`, `center=True` (0.608), và `center=True` cao hơn `center=False` ở hầu hết các mức n_neighbors. Các cấu hình nằm trong khoảng 0.51–0.61, xấp xỉ độ rộng CI (khoảng ±0.10), nên chưa kết luận được cấu hình nào tốt hơn. Tác giả cần quyết định có đổi tham số mặc định hay không.

5. **Kết quả và nhận xét.** Dev (dữ liệu **khảo sát**, 45 người; dev có 9 truy vấn người dùng cũ, 2 người dùng mới, 40 tình huống; tham số mặc định): NDCG@5 = 0.551 (CI 95% 0.454–0.654), P@5 = 0.251, Hit@5 = 0.686. Theo nhóm NDCG@5: warm 0.658, cold 0.715, scenario 0.280. Vi phạm ràng buộc: 0%.
   - **M1 thấp hơn baseline phổ biến** (0.656) có ý nghĩa thống kê: so ghép cặp trên cùng truy vấn, M1 − phổ biến = −0.106 (CI 95% −0.158; −0.056). M1 vẫn cao hơn M0 metadata (0.402) và baseline ngẫu nhiên (0.360).
   - Nhóm cold (0.715) bằng đúng baseline phổ biến vì người dùng mới được xử lý bằng độ phổ biến, không phải do cosine.
   - Nhóm warm (0.658) thấp hơn baseline phổ biến (0.791): sự giống nhau về ảnh giữa các món không dự đoán tốt sở thích của người trả lời khảo sát. Nhóm scenario (0.280, phổ biến 0.463) thấp vì M1 không dùng thời tiết, bữa, ngân sách.
   - Hạn chế: chỉ có tín hiệu "giống ảnh", không dùng ngữ cảnh; dev nhỏ (11 người dùng và 40 tình huống).

**Phần mở rộng (không thay cho bản chính).** `ModelAnh` trong cùng file là bản kNN ở mức ảnh, có thêm ngữ cảnh và độ phổ biến, đã nộp trước đó. Trên dữ liệu khảo sát, `ModelAnh` đạt 0.632 (CI 95% 0.531–0.732). Kết quả ablation: tín hiệu ảnh không cải thiện có ý nghĩa thống kê (M1 − bỏ ảnh = −0.002, CI [−0.032; +0.026]); xem `results/m1/ablation_dev.csv`.

Lệnh tái lập (từ thư mục `benchmark`):
```powershell
$env:PYTHONIOENCODING = "utf-8"
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\thanhnhan_m1.py --grid n_neighbors=3,5,10,20,29 --grid center=False,True
# ghi tham số chọn vào __init__, rồi:
..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\thanhnhan_m1.py
..\.venv\Scripts\python.exe evaluate.py --only submissions\thanhnhan_m1.py
```
