# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Đồ án DS300 "Fud&U": ảnh món ăn Việt → nhận diện (30 món, dataset 30VNFoods) → gợi ý top-5 món. Tài liệu và comment viết bằng tiếng Việt, trả lời người dùng bằng tiếng Việt. `TIEN_DO.md` là nhật ký tiến độ (cập nhật lần cuối 2026-11-02, một số mục đã cũ, ví dụ M1 giờ đã nộp).

## Môi trường

Windows, PowerShell, venv ở `data-ag/.venv` (Python 3.14). Chạy script từ đúng thư mục của nó và luôn đặt UTF-8, nếu không in tiếng Việt sẽ lỗi:

```powershell
$env:PYTHONIOENCODING = "utf-8"          # hoặc python -X utf8
..\.venv\Scripts\python.exe <script>.py
```

Không có test runner, linter hay build chung. Mỗi thư mục có script riêng (bên dưới). Cache model tải về đặt ở `data-ag/.cache` (`HF_HOME`/`TORCH_HOME`) vì ổ C: gần đầy.

## Kiến trúc: 3 khối độc lập

1. **`cleaning/`** (clean ảnh): pipeline `00`–`10`, chạy tuần tự, mỗi bước đọc và ghi `manifest.csv` (1 dòng/ảnh) nên chạy lại được. Thứ tự đặc biệt: `04_outliers.py` (CLIP) chạy **trước** `03_duplicates.py`. Ảnh gốc trong `Images/` không bao giờ bị sửa; kết quả ra `Images_clean/`, ảnh bị loại vào `quarantine/<lý do>/`. Split **Test bị đóng băng**: không loại ảnh nào ở Test, khi trùng thì giữ bản ở Test. Chi tiết và lệnh: `cleaning/README.md`.
2. **`train/` + `runs/`** (nhận diện): `train/train_local.py --model convnext_tiny --epochs 20 --batch 32 --lr 2e-4` (thêm `--resume` nếu bị ngắt) đọc `kaggle_upload/` (ảnh cạnh ngắn 384px, gitignored). Kết quả ở `runs/<model>/` (`best.pt` gitignored). `train/eval_topk.py` đánh giá top-k.
3. **`recommend/` và `benchmark/`** (gợi ý): hai hệ riêng, đừng nhầm.
   - `recommend/recommender.py` là recommender của hệ thống demo (M0 + M5 + M6 chưa hoàn chỉnh), dựa trên metadata `recommend/dishes.csv`. API: `recommend(recognized=None, ctx=None, k=5)` với `Context` riêng. Demo end-to-end: `predict_and_recommend.py`; test: `test_recommend.py` (chạy trực tiếp, không pytest); kiểm tra dữ liệu: `validate_dishes.py dishes.csv`.
   - `benchmark/` là khung so sánh công bằng M0–M6. Đây là nơi thành viên nộp model.

### Benchmark (`benchmark/`)

Đọc `benchmark/README.md` (quy chế đầy đủ) và `benchmark/interface.py` trước khi viết model.

- Mỗi bài nộp là **1 file** `benchmark/submissions/<ten>_<mx>.py` có `class Model(Recommender)`, cài `fit(data: DataBundle)` (gọi 1 lần) và `recommend(query: Query, k=5) -> list[str]` (tối đa 5 **label** tên món, không phải điểm số). Bắt đầu từ `_template.py`.
- Chỉ dùng dữ liệu nhận qua `fit(data)`. Không tự đọc file, không đọc `queries_*.csv` hay `data/private/`, không truy cập mạng. Dùng `data.allowed(query)` để có sẵn danh sách món không vi phạm chay/dị ứng/ngân sách và không bị `exclude`. Cột Vi phạm trên bảng xếp hạng phải là 0%.
- Điểm = trung bình **NDCG@5** của 3 nhóm truy vấn (`warm`, `cold`, `scenario`), kèm CI 95% bootstrap. CI chồng nhau thì chưa kết luận được model nào hơn.
- `data/public/` phát cho mọi người; `data/private/queries_test.csv` (đáp án test) **gitignored, không đọc, không chia sẻ**. Test chỉ chấm 1 lần cuối do nhóm trưởng chạy. Tinh chỉnh tham số trên dev (`queries_dev.csv`).
- **Dữ liệu người dùng hiện lấy từ khảo sát Google Form** (45 người; `survey/chuyen_doi.py <file csv>` rồi `build_data.py --survey ../survey/out`; `chuyen_doi.py` tự loại người chấm ≥10 món cùng 1 điểm). `rating` là điểm 1–5 thật, đủ 3 nhóm truy vấn nhưng dev rất nhỏ (9 warm, 2 cold, 40 scenario). File CSV câu trả lời và `survey/out/` chứa thông tin dị ứng, gitignored. Bản Cookpad (`crawl/cookpad.py`, `rating` 4/5 = số lần đăng) ở `backup_cookpad_2026-12-22/`, bản giả lập ở `backup_gia_lap_2026-12-21/` (đều gitignored). Không chạy `build_data.py` thiếu `--survey`: sẽ ghi đè bằng dữ liệu giả lập.
- Giới hạn: `fit()` ≤ 300 s, `recommend()` ≤ 200 ms/truy vấn trung bình, cả file ≤ 900 s. Thư viện: numpy, pandas, scipy, scikit-learn, torch (thêm lightgbm hay gì khác phải báo nhóm trưởng).

Lệnh (từ `data-ag\benchmark`):

```powershell
..\.venv\Scripts\python.exe evaluate.py --only submissions\thanhnhan_m1.py   # chấm 1 file trên dev
..\.venv\Scripts\python.exe evaluate.py                                      # chấm mọi file trong submissions/ trên dev
..\.venv\Scripts\python.exe evaluate.py --split test                         # CHỈ nhóm trưởng; cần data/private/
..\.venv\Scripts\python.exe build_data.py [--survey D:\khao_sat] [--pack-only]  # nhóm trưởng: dựng lại gói dữ liệu / zip
```

Kết quả: `results/leaderboard_dev.md|csv`, `results/dev/<file>.json` (có `traceback` nếu bài lỗi). Trong code có thể gọi `from evaluate import quick_eval; quick_eval(Model())`. Mốc tham chiếu: `baseline_random.py`, `baseline_popular.py`, `m0_metadata.py`.

### M1 (Thành Nhân)

`M1/` giữ bản nộp gốc **nguyên vẹn** (báo cáo, zip, code). `benchmark/submissions/thanhnhan_m1.py` (merge từ nhánh `thanhnhan_m1`) có 2 class: `Model` là cosine 30×30 trên `dish_emb` (bản được `evaluate.py` chấm), `ModelAnh` là bản nộp gốc giữ nguyên (giống `M1/thanhnhan_m1.py`), dùng cho ablation. `M1/M1_bao_cao_sua.docx` là báo cáo đã chỉnh số liệu. `benchmark/m1_ablation_dev.py` (ablation đã sửa lỗi cộng đôi popularity ở fallback), `m1_danh_gia_anh.py`, `m1_ly_do_llm.py` ghi vào `benchmark/results/m1/`. Kết luận trên dữ liệu khảo sát: tín hiệu ảnh không cải thiện có ý nghĩa thống kê (`ModelAnh` − bỏ ảnh = −0.002, CI [−0.032; +0.026]); điểm đến từ ngữ cảnh và độ phổ biến. `Model` (cosine) đạt 0.551, thấp hơn phổ biến có ý nghĩa (−0.106 [−0.158; −0.056]).

## Quy tắc làm việc

- Không sửa ảnh gốc `Images/`, và không sửa bài nộp của người khác. Mỗi người chỉ sửa file của mình; đổi `interface.py`, `evaluate.py` hay `build_data.py` phải qua nhóm trưởng.
- Không chạy `evaluate.py --split test` và không đọc `benchmark/data/private/` trừ khi nhóm trưởng yêu cầu rõ.
- Dữ liệu lớn/nhạy bị gitignore (`Images*/`, `quarantine/`, `kaggle_upload*`, `*.pt`, `cleaning/clip_emb.npy`, `benchmark/data/private/`, `.venv/`): đừng `git add` chúng.
- Số liệu báo cáo phải khớp tập chuẩn: sau clean là 24,564 ảnh (Train 17,062 / Val 2,462 / Test 5,040). `cleaning/README.md` còn ghi số cũ 24,697 (trước review tay).

## Yêu cầu nộp bài M1–M4 (theo mô tả nhóm trưởng)

Mỗi phương pháp M1–M4 nộp 4 thứ:
1. **Một file code** chạy được: học từ dữ liệu train và trả điểm cho đủ 30 món của một người dùng. Dùng chung `dish_id` 1–30 và bộ chia có sẵn, không tự chia lại.
2. **Bảng điểm dự đoán** CSV: mỗi dòng một người dùng, 30 cột điểm (nhóm trưởng nạp vào script đánh giá chung và M6).
3. **Chỉ số** trên cùng tập kiểm tra: Precision@5, NDCG@5, tốt nhất thêm Hit Rate.
4. **Đoạn mô tả** khoảng nửa trang cho chương Methods: ý tưởng, đầu vào, tham số đã chọn và lý do.

Nội dung riêng: M1 dùng `dish_emb.npy` và ma trận cosine 30×30 (món gần các món user thích); M2 dùng đặc trưng từ `dishes.csv` + embedding, Logistic Regression dự đoán rating ≥ 4; M3 dùng ma trận user×món, tương đồng Pearson giữa các món, chọn k; M4 dùng SVD hoặc ALS, kèm bảng thử số vector ẩn (vd 5, 10, 20).

## Chưa thống nhất (hỏi nhóm trưởng trước khi dựa vào)

Mô tả trên và bản mô tả khác trong nhóm (`src/base.py`, `src/eval.py`, `fit(ratings, dishes, dish_emb)`, `score(user_id, ctx) -> 30 điểm`, `ratings_test`, `outputs/mX_scores.csv`) **không khớp repo này**: repo không có `src/`, `score()`, `outputs/` hay `ratings_test`, và chấm bằng `benchmark/evaluate.py` (NDCG@5 trung bình 3 nhóm truy vấn, `recommend()` trả tên món). Cũng chưa có script xuất bảng 30 cột điểm.

Cho đến khi nhóm trưởng xác nhận quy ước nào là chính thức, code mới theo interface benchmark. Nếu cần bảng điểm 30 cột, thêm `score(user_id, ctx)` vào file của mình thay vì sửa `interface.py`/`evaluate.py`.

## M1–M4 của nhóm trưởng (đã dựng)

`benchmark/submissions/nhomtruong_m{1,2,3,4}.py`: mỗi file có `score(user_id) -> 30 điểm` (vị trí i = dish_id i+1) và `recommend()` bọc ngoài. `benchmark/m1_m4_run.py --tune` ghi bảng thử tham số vào `results/m1_m4/tuning_mX.csv`; chạy không cờ thì xuất `benchmark/outputs/mX_scores.csv` (45 user × 30 cột) và `results/m1_m4/metrics_dev.csv`. Tham số mặc định trong file là giá trị chọn trên dev.

**Gói thành viên:** `benchmark/goi_thanh_vien.zip` do `build_data.py --pack-only` đóng gói, chỉ gồm tài liệu, `interface.py`, `evaluate.py`, `chay_phuong_phap.py` (thử tham số + xuất `outputs/<file>_scores.csv` + chỉ số), dữ liệu public và 4 file mẫu/baseline trong `submissions/`. Bài nộp (kể cả `nhomtruong_m*.py` và `thanhnhan_m1.py`) cố ý **không** vào gói; whitelist nằm trong `pack_for_members()`. Phân công: M1 Thành Nhân, M2 và M5 Chí Nhân, M3 và M4 Trsi, M6 nhóm trưởng (xem `HUONG_DAN_TRAIN.md` mục 0).
