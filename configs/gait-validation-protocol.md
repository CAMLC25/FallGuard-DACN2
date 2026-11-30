# Thu và đánh dấu các lượt đi để kiểm chứng FallGuard

## Quay video

Cho đợt thử đầu, dùng mã `P01`, `P02`, `P03` và quay ba lượt riêng cho mỗi người. Một lượt khoảng 10–15 giây. Người tham gia đi tự nhiên trong phần khung hình thấy rõ bàn chân. Để chạy đối chiếu, dùng các video tự quay có sự đồng ý của người tham gia.

- Giữ camera cố định và đủ sáng. Ưu tiên góc ngang hoặc chéo, thấy trọn người và cả hai bàn chân trong đoạn được chọn.
- Giữ cùng góc máy, hướng, điều kiện ánh sáng và đường đi trong các lượt lặp. Nếu thử góc khác, dùng một đợt riêng để không gộp sai điều kiện.
- Lưu các video vào `data/evaluation/gait-validation/` theo tên `P01-R01.mp4`, `P01-R02.mp4`, `P01-R03.mp4` và tương tự cho các mã người còn lại. Ghi một người trên mỗi clip. Giữ tệp nguyên gốc sau khi đã đánh dấu.

## Đánh dấu mốc tiếp đất

Chạy từ thư mục gốc dự án. Đánh dấu trên video gốc trước khi xem kết quả đo của FallGuard.

```powershell
.\.venv-app\Scripts\python.exe -m scripts.annotate_gait --video data/evaluation/gait-validation/P01-R01.mp4 --id P01-R01 --person P01
```

| Phím | Thao tác |
|---|---|
| `A` / `D` | Lùi hoặc tiến một khung hình |
| `J` / `K` | Lùi hoặc tiến 10 khung hình |
| `I` / `O` | Đặt khung bắt đầu hoặc kết thúc đoạn đo |
| `L` / `R` | Ghi chân trái hoặc chân phải tại khung hiện tại, theo bên của người đi |
| `X` | Xóa mốc ở khung hiện tại |
| `S` / `Esc` | Lưu và đóng, hoặc thoát lượt chỉnh sửa |

Chọn một đoạn liên tục có hai bàn chân quan sát được, từ đầu đến cuối một lượt đi thẳng. Bỏ đoạn chờ, quay đầu hoặc khuất chân bằng cách chỉnh điểm đầu và cuối. Đánh dấu khung đầu tiên thấy giày hoặc bàn chân chạm sàn, dùng các khung kế tiếp để xác nhận. Nếu phần lớn đoạn có mốc khó nhìn, ghi nhận và dùng một đoạn rõ hơn. Tránh đánh dấu một bước chỉ dựa vào nhịp đều của các bước trước.

Mỗi lần lưu, công cụ thêm hoặc cập nhật lượt trong `data/evaluation/gait-validation/manifest.json`. Mở lại cùng lệnh để sửa mốc của lượt đã lưu. Nếu đã có bảng đánh dấu, có thể nhập CSV có hai cột `foot,frame` với số khung bắt đầu từ 0. Thêm `--marks duong-dan.csv --first-frame N --last-frame M` vào lệnh trên.

## Chạy đối chiếu

```powershell
.\.venv-app\Scripts\python.exe -m scripts.evaluate_gait --manifest data/evaluation/gait-validation/manifest.json --out reports/gait-validation-recorded.json
```

Đọc `comparison` cho từng lượt. Công cụ so khớp mốc theo đúng chân với dung sai 0,2 giây, ghi số mốc khớp, dư, thiếu, sai số thời điểm, sai số chu kỳ cùng chân, nhịp bước và CV. Kết quả `null` biểu thị chỉ số chưa đo được. Xem `repeatability_by_person` để biết số lượt hợp lệ có đủ cả đánh dấu và kết quả máy, độ lệch chuẩn qua các lượt và độ lệch chuẩn của sai số. Từ hai lượt hợp lệ trở lên mới có độ lệch chuẩn. Kết quả có thể phản ánh cả thay đổi thật trong các lượt đi.

Sau khi chốt mốc, dùng cùng manifest để so sánh các phiên bản bộ đo. Ghi riêng các lượt dùng để điều chỉnh thuật toán khi tổng hợp kết quả kiểm chứng.
