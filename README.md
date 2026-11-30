# FallGuard — Đồ án chuyên ngành 2

FallGuard là ứng dụng Windows giám sát té ngã qua webcam hoặc video. Ứng dụng xác nhận sự kiện theo điểm rủi ro, lưu lịch sử vào SQLite và có thể phát chuông hoặc gửi cảnh báo Telegram kèm ảnh. Đồ án cũng xây dựng mô hình nghiên cứu nguy cơ có ít nhất một lần té ngã trong 12 tháng và thử nghiệm đo dáng đi từ camera.

## Repo nền, checkpoint và phần nhóm triển khai

FallGuard tham khảo và sử dụng trực tiếp các thành phần từ [Project-monitoring-model của Quốc Cường (QuocCuong66)](https://github.com/QuocCuong66/Project-monitoring-model), tại [commit 24b4361f759c73be9764a407306a5d6530162e96](https://github.com/QuocCuong66/Project-monitoring-model/commit/24b4361f759c73be9764a407306a5d6530162e96). Mã tham chiếu giữ nguyên thông báo **Copyright (c) 2026 Quốc Cường** và [giấy phép MIT](third_party/Project-monitoring-model-LICENSE.txt).

| Thành phần | Nguồn và cách sử dụng |
| --- | --- |
| Luồng cảnh báo mặc định | [ReferencePipeline](fallguard/reference_pipeline.py) tích hợp bộ chấm điểm rủi ro, máy trạng thái xác nhận, cooldown và ByteTrack từ repo nền. Dashboard dùng luồng này cho mọi phiên. |
| ONNX dùng khi demo | [Cấu hình mặc định](configs/runtime.json) nạp RTMO-s và checkpoint Transformer **best_st_transformer.onnx** từ thư mục model của repo nền. Trọng số Transformer đang chạy là trọng số có sẵn của repo nền. Mục **Kết quả mô hình** hiển thị nguồn checkpoint. |
| Bản sửa theo dõi | [Script cài đặt](scripts/setup_reference.py) lấy commit đã ghim vào **reference/Project-monitoring-model**, sau đó áp dụng [bản vá giữ ID theo dõi của FallGuard](third_party/reference-tracking.patch). Mã nguồn repo nền được lấy riêng khi cài. |
| Transformer nhóm huấn luyện | Nhóm tham khảo kiến trúc chiếu không gian và Transformer thời gian, cùng ánh xạ lớp của repo nền. Nhóm tự chuẩn bị dữ liệu NTU 2D và huấn luyện trọng số từ đầu bằng PyTorch. Lượt chạy hoàn tất 18/20 epoch, checkpoint tốt nhất ở epoch 16. [Cấu hình đối chiếu](configs/runtime-ntu-candidate.json) dùng bản xuất ONNX này. |
| Phần nhóm triển khai | Dashboard FastAPI, chọn nguồn webcam/video, hiển thị FPS, lưu phiên và lịch sử sự kiện SQLite, lọc cảnh báo trùng, theo dõi sau cảnh báo, chuông và Telegram, đo dáng đi từ camera, cùng mô hình Logistic Regression cho nghiên cứu 12 tháng. |

## Cài và chạy trên Windows

Yêu cầu Git và Python 3.11. Mở PowerShell tại thư mục gốc sau khi clone repo.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -SkipTraining
.\.venv-app\Scripts\python.exe -m scripts.setup_reference
powershell -ExecutionPolicy Bypass -File .\scripts\demo.ps1
```

Mở [dashboard cục bộ](http://127.0.0.1:8000/). Nếu terminal báo FallGuard đang chạy, mở lại địa chỉ đó. Có thể truyền **-Port 8001** nếu cổng mặc định đang được ứng dụng khác sử dụng.

1. Để dùng webcam, chọn **Webcam**, nhập **0** và bấm **Bắt đầu**. Khung giám sát hiển thị FPS xử lý thực tế và ID theo dõi.
2. Để dùng video riêng, chọn **File video → Mở tệp video khác**, chọn tệp MP4 hoặc AVI rồi bấm **Bắt đầu**. Danh sách video mẫu hiển thị các tệp hiện có trên máy. Bản tải lên được lưu tạm và dọn khi phiên kết thúc.
3. Mở **Lịch sử cảnh báo** để xem sự kiện và kết quả gửi. Mở **Đo dáng đi** để tạo hồ sơ và lưu nhịp bước cùng độ biến thiên thời gian chu kỳ bước (CV) khi lượt đo đạt điều kiện.
4. Với dữ liệu mẫu đã chuẩn bị, dùng **Té ngã · thử cảnh báo** (subject-01-fall-14.mp4, ghi nhận cảnh báo ở khoảng giây 4,99 trong lần kiểm thử) và **Cúi nhặt đồ · ca đối chứng**. Xem [kịch bản và nguồn video kiểm thử](configs/evaluation-step1.md).

Môi trường **.venv-app** chạy ONNX Runtime DirectML. [Cấu hình mặc định](configs/runtime.json) chọn DirectML cho RTMO-s và Transformer trên adapter 0 của máy thử nghiệm RTX 4060. Repo có [cấu hình CPU](configs/runtime-cpu.json) và [cấu hình RTMO GPU, Transformer CPU](configs/runtime-gpu.json) cho các lượt kiểm tra riêng. **.venv-train** dùng PyTorch CUDA cho Transformer và scikit-learn CPU cho Logistic Regression. Chạy **scripts/setup.ps1** không có **-SkipTraining** để cài cả môi trường huấn luyện.

## Cảnh báo và Telegram

FallGuard lấy sự kiện xác nhận từ luồng rủi ro, lọc cảnh báo trùng và lưu vào **data/events.sqlite3**. Chuông và Telegram chạy ngoài luồng video. Sau khi đã gửi cảnh báo, ứng dụng tiếp tục theo dõi cùng người và sự kiện, ghi nhận cử động, đứng dậy, mất quan sát hoặc **hơn 15 giây nằm bất động liên tục**. Cử động hoặc mất quan sát ngắt bộ đếm bất động. Khi mất dấu hay ID bị đổi đột ngột, lịch sử có thể ghi **Mất quan sát**. Ngoài luồng mặc định, [cấu hình CLI đối chứng](configs/runtime-immobile-15s.json) dùng mốc bất động để xác nhận sự kiện.

1. Tạo bot qua [@BotFather](https://core.telegram.org/bots/features#botfather), mở chat với bot và gửi **/start**. Dùng API [getUpdates](https://core.telegram.org/bots/api#getupdates) để lấy **message.chat.id** từ tin vừa gửi.
2. Tạo tệp **.env** tại thư mục gốc, điền hai giá trị rồi khởi động lại ứng dụng. Tệp này đã được đưa vào **.gitignore**.

   ```dotenv
   TELEGRAM_BOT_TOKEN=TOKEN_CUA_BAN
   TELEGRAM_CHAT_ID=CHAT_ID_CUA_BAN
   ```

3. Vào **Thông báo**, bấm **Gửi tin thử** để kiểm tra văn bản, bật **Gửi tin nhắn Telegram** và lưu cài đặt. Có thể nghe thử chuông ngay trên máy chạy ứng dụng.
4. Ở **Giám sát**, bật **Bật thông báo cho phiên** trước khi chạy. Cảnh báo thật gửi ảnh chụp tại thời điểm phát hiện, dùng ảnh đã làm mờ vùng đầu từ pipeline tham chiếu và viền đỏ cho người cần kiểm tra. Tin nhắn có ID trong phiên, giờ UTC và điểm rủi ro. Nếu gửi ảnh thất bại, ứng dụng thử gửi văn bản và ghi kết quả trong lịch sử.

## Kết quả thực nghiệm

| Hạng mục | Kết quả |
| --- | --- |
| 10 clip đánh giá ban đầu | Checkpoint repo nền phát hiện **1/4** ca ngã, checkpoint NTU của nhóm phát hiện **0/4**. Cả hai có **0/6** clip sinh hoạt bị báo nhầm. Ca MCFD được repo nền xác nhận ở giây **35,60**. Ba clip ngã URFD chỉ còn khoảng 2,3–2,6 giây sau mốc ngã và không tạo cảnh báo xác nhận. |
| 8 clip GMDCSA-24 bổ sung | Cả hai checkpoint phát hiện **4/6** ca ngã và có **0/2** clip sinh hoạt bị báo nhầm, sau khi lọc sự kiện trùng. Tổng trên 18 clip là **5/10** với repo nền, **4/10** với checkpoint NTU và **0/8** báo nhầm với mỗi checkpoint. Ca MCFD là lý do giữ checkpoint repo nền cho demo. |
| Transformer huấn luyện trên NTU 2D | **51.146** cửa sổ, chia official xsub thành **36.377 train / 14.769 validation**. Macro-F1 validation **0,8118** ở epoch 16. Sai số tuyệt đối lớn nhất khi đối chiếu ONNX/PyTorch là **7,15e-7** trên một cửa sổ validation. Validation được dùng để chọn checkpoint. |
| Webcam trên laptop Windows | Một lượt CLI 300 khung đạt **26,22 FPS**, suy luận trung bình **17,76 ms**. Lượt đối chứng MP4 90 khung đạt **33,61–34,67 FPS** với hai model DirectML và **28,29–33,33 FPS** với RTMO DirectML, Transformer CPU. Đây là các phép đo riêng trên Ryzen 7 8745H, RAM 16 GB và RTX 4060 Laptop 8 GB. |
| Gait từ camera | Bộ đo theo hướng đi khớp **8/8** mốc trên đoạn MCFD dùng để phát triển và **1/4** mốc trên đoạn URFD kiểm tra độc lập. Clip GMDCSA-24 ngồi yên có **0** mốc báo dư. |
| Logistic Regression 12 tháng | **249 người**, gồm 96 người có ngã. ROC-AUC ngoài fold **0,5498** và Brier **0,23750**. Baseline theo tỷ lệ ngã trong train fold đạt Brier **0,23693**. |

Các kết quả cảnh báo phản ánh bộ clip đã chạy. Đồ án còn cần hoàn tất bộ 30 tình huống cảnh báo và thu các lượt đi lặp độc lập để đánh giá phép đo từ camera. Nhật ký và checkpoint thực nghiệm nằm cục bộ trong **reports/** và **checkpoints/**. [Sơ đồ kiến trúc](reports/plantuml/architecture.png), [sơ đồ ca sử dụng](reports/plantuml/use-case.png) và [ERD](reports/plantuml/erd.png) có trong repo.

## Tái lập huấn luyện và đánh giá

### Transformer nhận diện hành động

Chỉ tải bản **ntu60_2d.pkl** từ [MMAction2 Skeleton Dataset](https://mmaction2.readthedocs.io/en/latest/dataset_zoo/skeleton.html). Dữ liệu dùng COCO-17, 30 mẫu mỗi cửa sổ, 15 Hz và thứ tự 10 lớp trong [fallguard/common.py](fallguard/common.py). Các ví dụ dưới đây dùng ổ D, có thể thay bằng đường dẫn khác mà máy còn đủ RAM và dung lượng đĩa.

```powershell
.\.venv-app\Scripts\python.exe scripts/download_data.py ntu --directory 'D:\datasets\ntu'
.\.venv-train\Scripts\python.exe -m fallguard.prepare --dataset-dir 'D:\datasets\ntu' --check-only
.\.venv-train\Scripts\python.exe -m fallguard.prepare --dataset-dir 'D:\datasets\ntu'
powershell -ExecutionPolicy Bypass -File .\scripts\check-gpu.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\benchmark.ps1 -DatasetDir 'D:\datasets\ntu' -CheckpointDir checkpoints/benchmark
```

Bước chuẩn bị kiểm tra RAM và đĩa trước khi nạp pickle rồi ghi cửa sổ bằng memory mapping. Bắt đầu với batch 32 và 0 worker. Lượt thử trên RTX 4060 mất **60,58 giây train**, **76,12 giây** khi tính cả validation, với RAM đỉnh tiến trình **1,43 GiB** và VRAM PyTorch allocated đỉnh **52,11 MiB**. [Cấu hình lượt chính](configs/train-main.json) đặt 20 epoch. Chỉnh đường dẫn dữ liệu trong cấu hình nếu dùng thư mục khác, rồi chọn thư mục checkpoint mới cho mỗi lượt chạy.

```powershell
.\.venv-train\Scripts\python.exe -m fallguard.train --config configs/train-main.json --checkpoint-dir checkpoints/official-repeat --benchmark-report checkpoints/benchmark/report.json --export
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-gmdcsa-holdout.csv --out reports/repeat-upstream
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-gmdcsa-holdout.csv --config configs/runtime-ntu-candidate.json --out reports/repeat-ntu
```

Cấu hình đối chiếu NTU cần trỏ tới checkpoint ONNX của nhóm. Hướng dẫn chuẩn bị video, phiên bản manifest và cách chấm cảnh báo có trong [quy trình đánh giá](configs/evaluation-step1.md). Xem [quy trình đánh dấu mốc dáng đi](configs/gait-validation-protocol.md) để lặp lại đánh giá gait.

### Nghiên cứu nguy cơ 12 tháng

Mô hình sử dụng hai đặc trưng từ cảm biến đeo trong bộ dữ liệu Al Abiad v2.0, **Cadence** theo bước/phút và **Cov_stridetime** theo phần trăm. Tập phân tích giữ các dòng được theo dõi đủ 365 ngày và định nghĩa nhãn là **nb_falls >= 1**. Nested cross-validation fit tiền xử lý và mô hình trong train fold, chọn hệ số C theo Brier score. Dashboard hiện lưu phép đo camera theo hồ sơ. Dự báo cá nhân từ các phép đo camera cần dữ liệu theo dõi để kiểm chứng. [Dữ liệu Al Abiad](https://doi.org/10.57745/NTQLDA) · [Bài báo](https://aging.jmir.org/2023/1/e49587/).

```powershell
.\.venv-train\Scripts\python.exe -m fallguard.risk train
.\.venv-train\Scripts\python.exe -m fallguard.risk evaluate
.\.venv-train\Scripts\python.exe -m fallguard.risk predict --cadence 108.79 --cv-percent 3.016
```

Hai giá trị trong lệnh predict là **đầu vào giả lập** dùng để minh họa cách chạy mô hình nghiên cứu.

### Kiểm thử ứng dụng

```powershell
.\.venv-app\Scripts\python.exe -m pytest tests --ignore=tests/test_risk.py -q
.\.venv-train\Scripts\python.exe -m pytest tests/test_risk.py -q
.\.venv-app\Scripts\python.exe -m fallguard.video --camera 0 --frames 300 --show --report reports/webcam-demo-timing.json
```

Có thể chạy [recheck_runtime.py](scripts/recheck_runtime.py) và [recheck_video.py](scripts/recheck_video.py) để đo lại hiệu năng. Báo cáo webcam tách FPS xử lý với khoảng cách giữa các khung và độ trễ suy luận.

## Các nguồn khác

- RTMO-s đến từ [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose), mã nguồn được phát hành theo Apache-2.0. FallGuard nhận tệp ONNX qua repo tham chiếu đã ghim.
- Dữ liệu và checkpoint NTU tuân theo điều kiện nghiên cứu phi thương mại của nguồn. Bộ dữ liệu Al Abiad công bố giấy phép Etalab 2.0 trong metadata.
- Clip [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) dùng để kiểm tra luồng video cơ bản. Nguồn MCFD, URFD và GMDCSA-24 được ghi trong [kế hoạch đánh giá](configs/evaluation-step1.md).
- Các benchmark cũ, chi tiết tiền xử lý và nhật ký thử nghiệm còn trong [phiên bản README trước](https://github.com/CAMLC25/FallGuard-DACN2/blob/a1e7465f19f348b1ca5767afd9111c55104cdf06/README.md).
