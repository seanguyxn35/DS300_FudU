/**
 * Tạo Google Form khảo sát sở thích món ăn. Dán vào https://script.google.com rồi chạy hàm taoForm().
 * Câu trả lời đổi sang users.csv / ratings.csv / scenarios.csv bằng chuyen_doi.py.
 * KHÔNG sửa tiêu đề câu hỏi và tên món trong form: chuyen_doi.py đọc theo các chữ đó.
 */

// [tên món, giá thấp nhất] theo recommend/dishes.csv
const MON = [
  ['Phở', 40000], ['Bánh bèo', 15000], ['Cơm tấm', 35000], ['Bún mắm', 60000], ['Bánh chưng', 10000],
  ['Mì Quảng', 35000], ['Gỏi cuốn', 20000], ['Bánh canh', 30000], ['Cá kho tộ', 35000], ['Bánh tráng nướng', 20000],
  ['Bún bò Huế', 40000], ['Bánh cuốn', 20000], ['Hủ tiếu', 35000], ['Bánh giò', 15000], ['Cao lầu', 40000],
  ['Bánh xèo', 30000], ['Xôi xéo', 15000], ['Canh chua', 35000], ['Bánh pía', 15000], ['Bún riêu', 35000],
  ['Bánh mì', 15000], ['Bún đậu mắm tôm', 30000], ['Bánh khọt', 50000], ['Cháo lòng', 22000], ['Bánh tét', 10000],
  ['Bún thịt nướng', 35000], ['Bánh bột lọc', 20000], ['Nem chua', 25000], ['Bánh căn', 40000], ['Bánh đúc', 10000],
];

// Mỗi người trả lời 1 nhóm (theo tháng sinh): [thời tiết, bữa, ngân sách, món vừa ăn hoặc '']
const TINH_HUONG = {
  'Tháng 1–3': [['nóng', 'sáng', 30000, ''], ['mưa', 'tối', 50000, 'Phở'],
                ['lạnh', 'trưa', 70000, ''], ['nóng', 'ăn vặt', 50000, 'Gỏi cuốn']],
  'Tháng 4–6': [['lạnh', 'sáng', 50000, 'Bánh cuốn'], ['nóng', 'trưa', 50000, ''],
                ['mưa', 'ăn vặt', 30000, ''], ['lạnh', 'tối', 100000, 'Bún bò Huế']],
  'Tháng 7–9': [['mưa', 'sáng', 50000, ''], ['nóng', 'tối', 70000, 'Bún thịt nướng'],
                ['lạnh', 'ăn vặt', 30000, 'Bánh mì'], ['mưa', 'trưa', 100000, '']],
  'Tháng 10–12': [['nóng', 'trưa', 70000, 'Cơm tấm'], ['lạnh', 'tối', 50000, ''],
                  ['mưa', 'sáng', 30000, 'Xôi xéo'], ['nóng', 'tối', 100000, '']],
};

const tien = n => String(n).replace(/\B(?=(\d{3})+$)/g, '.') + 'đ';

function taoForm() {
  const form = FormApp.create('Khảo sát sở thích món ăn Việt Nam');
  form.setDescription(
    'Chào bạn! Nhóm sinh viên môn DS300 đang làm đồ án gợi ý món ăn Việt Nam.\n\n' +
    '• Thời gian: khoảng 5 phút.\n' +
    '• Khảo sát ẩn danh, không hỏi tên, email hay số điện thoại.\n' +
    '• Nhóm có hỏi về dị ứng thực phẩm để không gợi ý nhầm món.\n' +
    '• Câu trả lời chỉ dùng cho đồ án và báo cáo tổng hợp.\n\n' +
    'Không có câu trả lời đúng hay sai, bạn cứ chọn theo sở thích thật của mình.');
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('Cảm ơn bạn đã tham gia khảo sát!');

  // 1. Đồng ý
  const dongY = form.addMultipleChoiceItem().setTitle('Bạn từ 18 tuổi trở lên và đồng ý tham gia khảo sát?').setRequired(true);

  // 2. Hồ sơ -> users.csv
  form.addPageBreakItem().setTitle('Phần 1: Về bạn');
  chon(form, 'Khẩu vị của bạn gần với miền nào nhất?', ['Bắc', 'Trung', 'Nam'])
    .setHelpText('Thường là nơi bạn lớn lên hoặc quen ăn từ nhỏ.');
  chon(form, 'Bạn có ăn chay không?', ['Có', 'Không'])
    .setHelpText('Chọn "Có" nếu bạn chỉ ăn món chay. Ăn chay vài ngày trong tháng thì chọn "Không".');
  form.addCheckboxItem().setTitle('Bạn dị ứng với thực phẩm nào?').setRequired(true)
    .setChoiceValues(['Không dị ứng', 'Hải sản', 'Đậu phộng', 'Gluten', 'Trứng', 'Đậu nành', 'Sữa'])
    .setHelpText('Có thể chọn nhiều. Chỉ chọn món bạn phải tránh, không tính món bạn không thích.');
  chon(form, 'Bạn thường chi tối đa bao nhiêu cho một phần ăn?', [30000, 50000, 70000, 100000].map(tien));

  // 3. Chấm 30 món -> ratings.csv
  form.addPageBreakItem().setTitle('Phần 2: Bạn thích món nào?')
    .setHelpText('1 = rất không thích, 2 = không thích, 3 = bình thường, 4 = thích, 5 = rất thích.\n' +
      'Chưa từng ăn thì chọn "Chưa ăn", đừng đoán. Trên điện thoại, bạn vuốt ngang để thấy đủ các cột.');
  for (let i = 0; i < 3; i++) {
    form.addGridItem().setTitle(`Chấm điểm món ăn (${i + 1}/3)`).setRequired(true)
      .setRows(MON.slice(i * 10, i * 10 + 10).map(m => m[0]))
      .setColumns(['1', '2', '3', '4', '5', 'Chưa ăn']);
  }

  // 4. Chia nhóm tình huống -> scenarios.csv
  form.addPageBreakItem().setTitle('Phần 3: Chọn món theo tình huống');
  const thangSinh = form.addMultipleChoiceItem().setTitle('Bạn sinh vào khoảng tháng nào?').setRequired(true)
    .setHelpText('Chỉ dùng để chia đều các bộ câu hỏi.');
  const nhom = Object.keys(TINH_HUONG).map((ten, i) => {
    const trang = form.addPageBreakItem().setTitle('Phần 3: Bạn sẽ ăn gì?')
      .setHelpText('Với mỗi tình huống, chọn 1 đến 3 món bạn muốn ăn nhất. Danh sách chỉ gồm món vừa ngân sách.');
    // áp dụng khi làm xong trang ngay TRƯỚC: xong nhóm của mình thì nộp, không sang nhóm khác
    if (i > 0) trang.setGoToPage(FormApp.PageNavigationType.SUBMIT);
    TINH_HUONG[ten].forEach(([troi, bua, nganSach, vuaAn], j) => {
      form.addCheckboxItem().setRequired(true)
        .setTitle(`${'ABCD'[i]}${j + 1}. Trời ${troi}, bữa ${bua}, tối đa ${tien(nganSach)}` +
          (vuaAn ? `, gần đây vừa ăn ${vuaAn}` : '') + '. Bạn chọn món nào?')
        .setChoiceValues(MON.filter(m => m[1] <= nganSach && m[0] !== vuaAn).map(m => m[0]))
        .setValidation(FormApp.createCheckboxValidation()
          .setHelpText('Chọn tối đa 3 món.').requireSelectAtMost(3).build());
    });
    return thangSinh.createChoice(ten, trang);
  });
  thangSinh.setChoices(nhom);
  dongY.setChoices([
    dongY.createChoice('Đồng ý', FormApp.PageNavigationType.CONTINUE),
    dongY.createChoice('Không', FormApp.PageNavigationType.SUBMIT),
  ]);

  Logger.log('Sửa form: ' + form.getEditUrl());
  Logger.log('Gửi người trả lời: ' + form.getPublishedUrl());
}

function chon(form, cauHoi, luaChon) {
  return form.addMultipleChoiceItem().setTitle(cauHoi).setChoiceValues(luaChon).setRequired(true);
}
