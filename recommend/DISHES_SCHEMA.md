# Quy ước dishes.csv (metadata 30 món)

File `dishes.csv` có 30 dòng, mỗi món 1 dòng. Cột `label` là khóa nối với model nhận diện ảnh, **không được sửa**.

## Quy tắc chung
- Cột nhiều giá trị: ngăn bằng dấu `;`, không có khoảng trắng thừa, ví dụ `cay;đậm đà`.
- Cột enum / nhiều giá trị: chỉ dùng đúng các giá trị trong cột *Giá trị cho phép* (viết đúng dấu, đúng hoa/thường).
- Số: chỉ ghi chữ số, không dấu chấm/phẩy ngăn cách (`35000`, không phải `35.000`).
- **Nguồn tách riêng**: link cho calo ở `nguon_calo`, link cho giá ở `nguon_gia` (hiếm trang nào có cả hai). Giá lấy theo quán bình dân; ghi ngày xem giá vào `ngay_thu_thap` vì giá thay đổi theo thời gian.
- `vung_mien`: theo **xuất xứ** của món (không phải nơi bán nhiều nhất); không rõ xuất xứ thì ghi `Toàn quốc`.
- `loai_mon`: xếp theo **cách ăn, không theo tên món** (Bánh canh → Món nước, Bánh xèo → Bánh). Đã điền sẵn theo bảng bên dưới, chỉ sửa khi cả nhóm đồng ý.
- `nguyen_lieu_chinh`: 3–6 nguyên liệu, **chỉ chọn từ danh sách nguyên liệu bên dưới**. Thiếu thì thêm 1 dòng vào `nguyen_lieu.csv` (báo cả nhóm), không tự viết kiểu khác (`thịt bò`, `Bò`, `bò viên` → đều ghi `bò`).
- `di_ung`: validator tự suy chất dị ứng từ nguyên liệu (tôm/cua/cá/mực/mắm → hải sản, bột mì → gluten, trứng, đậu hũ → đậu nành, đậu phộng) và báo lỗi nếu bạn quên ghi. Có thể ghi thêm chất khác (nước chấm, topping).
- Tinh bột và đạm **không nhập tay**: code tự tách từ `nguyen_lieu_chinh` theo cột `nhom` của `nguyen_lieu.csv`.
- Lưu file dạng **CSV UTF-8** (Excel: *Save As → CSV UTF-8*; Google Sheets: *File → Download → CSV*).
- Kiểm tra trước khi nộp: `python validate_dishes.py dishes.csv` phải báo `KHÔNG CÓ LỖI`.

## Các cột

| Cột | Kiểu | Bắt buộc | Giá trị cho phép | Ý nghĩa | Ví dụ |
|---|---|---|---|---|---|
| `dish_id` | int | có | 1–30 | Số thứ tự 1–30 (điền sẵn) | `1` |
| `label` | key | có | tự do | Tên thư mục ảnh, khóa nối với model (điền sẵn, KHÔNG sửa) | `Bun bo Hue` |
| `ten_mon` | text | có | tự do | Tên món tiếng Việt có dấu (điền sẵn) | `Bún bò Huế` |
| `vung_mien` | enum | có | Bắc / Trung / Nam / Toàn quốc | Vùng miền theo XUẤT XỨ của món; không rõ xuất xứ thì ghi Toàn quốc | `Trung` |
| `tinh_thanh_goc` | text | không | tự do | Tỉnh/thành nổi tiếng với món | `Huế` |
| `loai_mon` | enum | có | Món nước / Món khô / Bánh / Cơm-Xôi / Cuốn-Gỏi / Canh-Kho / Ăn vặt-Khác | Nhóm món, xếp theo CÁCH ĂN không theo tên (điền sẵn theo bảng, chỉ sửa khi cả nhóm đồng ý) | `Món nước` |
| `vi_chinh` | multi | có | chua / cay / mặn / ngọt / béo / đậm đà / thanh / đắng (chọn 1–3) | Vị nổi bật | `cay;đậm đà` |
| `nguyen_lieu_chinh` | ingredient | có | danh sách nguyên liệu bên dưới (chọn 3–6) | Nguyên liệu chính, chỉ chọn từ nguyen_lieu.csv (thiếu thì thêm vào file đó) | `bún;bò;heo;sả;mắm` |
| `calo_kcal` | int | có | 50–2000 | Ước lượng calo cho 1 khẩu phần (kcal) | `550` |
| `khau_phan_g` | int | không | 50–2000 | Khối lượng 1 khẩu phần (gram) | `600` |
| `gia_min_vnd` | int | có | 5000–500000 | Giá thấp nhất 1 phần ở quán bình dân (VND) | `35000` |
| `gia_max_vnd` | int | có | 5000–500000 | Giá cao nhất 1 phần ở quán bình dân (VND) | `60000` |
| `bua_an` | multi | có | sáng / trưa / tối / ăn vặt | Bữa thường ăn | `sáng;trưa` |
| `thoi_tiet` | multi | có | nóng / lạnh / mưa / mọi thời tiết | Thời tiết phù hợp | `lạnh;mưa` |
| `an_chay` | enum | có | không / có / có phiên bản chay | Món có ăn chay được không | `có phiên bản chay` |
| `an_nong_nguoi` | enum | có | nóng / nguội / cả hai | Ăn nóng hay nguội | `nóng` |
| `di_ung` | multi | có | hải sản / đậu phộng / gluten / trứng / đậu nành / sữa / không | Chất dễ gây dị ứng có trong món (phải gồm cả chất suy ra từ nguyên liệu) | `hải sản` |
| `mo_ta_ngan` | text | có | ≤ 200 ký tự | Mô tả ngắn ≤ 200 ký tự | `Bún sợi to, nước dùng hầm xương...` |
| `nguon_calo` | url | có | tự do | Link nguồn cho calo (nhiều link ngăn bằng ;) | `https://...` |
| `nguon_gia` | url | có | tự do | Link nguồn cho giá: menu quán, app giao đồ ăn, bài báo (ngăn bằng ;) | `https://...` |
| `ngay_thu_thap` | date | có | YYYY-MM-DD (hoặc dd/mm/yyyy), từ 2025-01-01 đến hôm nay | Ngày lấy giá (giá thay đổi theo thời gian), dạng YYYY-MM-DD | `2026-10-15` |
| `nguoi_nhap` | text | không | tự do | Người nhập (để chia việc) | `An` |

## Nhóm món `loai_mon` (xếp theo cách ăn)

| Nhóm | Định nghĩa | Các món (điền sẵn) |
|---|---|---|
| Món nước | ăn trong tô có nước dùng, kể cả ít nước (Mì Quảng, Cao lầu) và cháo | Bánh canh, Bún bò Huế, Bún mắm, Bún riêu, Cao lầu, Cháo lòng, Hủ tiếu, Mì Quảng, Phở |
| Món khô | bún/mì không có nước dùng, ăn kèm nước chấm hoặc trộn | Bún đậu mắm tôm, Bún thịt nướng |
| Bánh | bánh mặn từ bột gạo/nếp/mì, ăn no như bữa chính hoặc bữa phụ | Bánh bèo, Bánh bột lọc, Bánh căn, Bánh chưng, Bánh cuốn, Bánh đúc, Bánh giò, Bánh khọt, Bánh mì, Bánh tét, Bánh xèo |
| Cơm-Xôi | cơm hoặc xôi là phần chính | Cơm tấm, Xôi xéo |
| Cuốn-Gỏi | cuốn bánh tráng/rau, chấm nước chấm | Gỏi cuốn |
| Canh-Kho | món ăn kèm cơm: canh, kho | Cá kho tộ, Canh chua |
| Ăn vặt-Khác | ăn chơi, ăn vặt, bánh ngọt, đặc sản làm quà; không thuộc các nhóm trên | Bánh pía, Bánh tráng nướng, Nem chua |

## Danh sách nguyên liệu (`nguyen_lieu.csv`)

Thêm nguyên liệu mới: mở `nguyen_lieu.csv`, thêm 1 dòng gồm `nguyen_lieu` (viết thường, có dấu), `nhom` (một trong: tinh bột, đạm, rau-gia vị, khác), `di_ung` nếu có, `ghi_chu` để giải thích.

| Nhóm | Nguyên liệu |
|---|---|
| tinh bột | bún, phở, mì, hủ tiếu, gạo, gạo nếp, bánh mì *(gluten)*, bánh tráng, bột gạo, bột năng, bột mì *(gluten)* |
| đạm | bò, heo, gà, vịt, tôm *(hải sản)*, cua *(hải sản)*, cá *(hải sản)*, mực *(hải sản)*, trứng *(trứng)*, đậu hũ *(đậu nành)*, chả, lòng, huyết, bì, lạp xưởng |
| rau-gia vị | rau thơm, giá, hành, nấm, sả, ớt, tỏi, chanh, me, cà chua, dứa, đậu bắp, bạc hà, dưa leo, đồ chua |
| khác | đậu xanh, đậu phộng *(đậu phộng)*, mắm *(hải sản)*, nước cốt dừa, sầu riêng |

*(in nghiêng)* = chất dị ứng tự suy ra. Xem cột `ghi_chu` trong file để biết mỗi tên bao gồm những gì (vd `heo` gồm thịt, sườn, giò heo; `mắm` là mắm đặc, không tính nước mắm chấm).

## Số ảnh mỗi món (tham khảo)

| label | Tên món | Train | Validate | Test |
|---|---|---:|---:|---:|
| Banh beo | Bánh bèo | 435 | 64 | 129 |
| Banh bot loc | Bánh bột lọc | 467 | 70 | 144 |
| Banh can | Bánh căn | 505 | 73 | 149 |
| Banh canh | Bánh canh | 657 | 97 | 193 |
| Banh chung | Bánh chưng | 311 | 46 | 102 |
| Banh cuon | Bánh cuốn | 776 | 113 | 228 |
| Banh duc | Bánh đúc | 444 | 65 | 133 |
| Banh gio | Bánh giò | 441 | 62 | 129 |
| Banh khot | Bánh khọt | 574 | 82 | 167 |
| Banh mi | Bánh mì | 899 | 129 | 268 |
| Banh pia | Bánh pía | 305 | 44 | 89 |
| Banh tet | Bánh tét | 463 | 66 | 138 |
| Banh trang nuong | Bánh tráng nướng | 539 | 79 | 159 |
| Banh xeo | Bánh xèo | 802 | 115 | 235 |
| Bun bo Hue | Bún bò Huế | 1036 | 149 | 306 |
| Bun dau mam tom | Bún đậu mắm tôm | 637 | 92 | 184 |
| Bun mam | Bún mắm | 535 | 77 | 155 |
| Bun rieu | Bún riêu | 793 | 113 | 231 |
| Bun thit nuong | Bún thịt nướng | 516 | 74 | 150 |
| Ca kho to | Cá kho tộ | 464 | 64 | 136 |
| Canh chua | Canh chua | 564 | 82 | 165 |
| Cao lau | Cao lầu | 426 | 62 | 124 |
| Chao long | Cháo lòng | 734 | 105 | 215 |
| Com tam | Cơm tấm | 638 | 93 | 189 |
| Goi cuon | Gỏi cuốn | 587 | 83 | 172 |
| Hu tieu | Hủ tiếu | 660 | 95 | 197 |
| Mi quang | Mì Quảng | 584 | 88 | 177 |
| Nem chua | Nem chua | 361 | 51 | 109 |
| Pho | Phở | 544 | 79 | 162 |
| Xoi xeo | Xôi xéo | 365 | 50 | 105 |

Ảnh mẫu của từng món: thư mục `samples/`.
