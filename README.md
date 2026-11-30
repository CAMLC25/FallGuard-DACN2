# Hệ thống cảnh báo té ngã và nghiên cứu nguy cơ 12 tháng

Dashboard dùng luồng cảnh báo theo điểm rủi ro của repo nền cho mọi phiên. Người dùng chọn nguồn video hoặc webcam rồi bấm **Bắt đầu**. Pipeline realtime sử dụng bộ chấm điểm, máy trạng thái và cooldown của repo tham chiếu để lưu sự kiện và gửi thông báo theo cấu hình cục bộ. Lượt đánh giá 10 clip ghi nhận **0 báo động xác nhận trên 6 clip không ngã** và một cảnh báo tại **35,60 giây** trên ca MCFD. Ba clip ngã URFD chỉ kéo dài khoảng **2,3–2,6 giây sau mốc ngã** và không tạo cảnh báo. Số liệu này chỉ mô tả bộ clip hiện có. Báo cáo ở `reports/evaluation-repo-risk/summary.json`.

Ở chế độ điểm rủi ro, dashboard cập nhật cột **Sau cảnh báo** cho cùng ID người và cùng sự kiện. Mốc **hơn 15 giây nằm bất động liên tục** là một trạng thái theo dõi sau cảnh báo. Cử động hoặc mất quan sát ngắt bộ đếm. Nếu tracker chuyển ID cũ sang một vị trí khác đột ngột, sự kiện hiển thị **Mất quan sát**. Ứng dụng xác nhận người đứng dậy khi nhãn đứng hoặc đi, thân người hướng thẳng và khung bao đứng cùng duy trì một giây. Lịch sử giữ trạng thái cuối và thời điểm đạt mốc bất động nếu có. Mỗi sự kiện chỉ có một lượt gửi thông báo.

**Đính chính benchmark (29/11/2026):** đo lại cùng 90 frame MP4, cùng model, chạy tuần tự các cấu hình rồi đảo thứ tự. Hai model DirectML: **33,61–34,67 FPS**; RTMO DirectML + Transformer CPU: **28,29–33,33 FPS**. CPU chậm hơn trong lần đo đối chứng này. Báo cáo `reports/video-recheck.json` và `reports/runtime-recheck.json` thay thế kết luận chọn CPU bên dưới; các số cũ vẫn giữ làm lịch sử khi máy chịu tải khác. Cấu hình mặc định cuối cùng đã **khôi phục cả hai model DirectML trên RTX 4060 (adapter 0)**. CPU dự phòng ở `configs/runtime-cpu.json`. Chưa đo lại webcam/trình duyệt trong lượt đối chứng này; không chuyển FPS MP4 thành cam kết webcam. Dùng `scripts/recheck_runtime.py` và `scripts/recheck_video.py` để lặp lại phép đo. Không tự đóng tiến trình của người dùng.

Mã triển khai mới trong `fallguard/`, dashboard FastAPI cục bộ trong `frontend/`. Repo gốc nằm riêng ở `reference/Project-monitoring-model`, commit `24b4361f759c73be9764a407306a5d6530162e96`. `configs/runtime.json` chọn checkpoint ONNX gốc. Trang **Kết quả mô hình** hiển thị checkpoint đang dùng và số liệu huấn luyện NTU của lượt chạy thử và lượt chính thức.

## Mở demo trên máy hiện tại

### Cài trên máy Windows mới

Cài Git và Python 3.11, rồi chạy từ thư mục repo. Bước cài runtime tham chiếu tải đúng commit đã kiểm thử và áp dụng bản sửa giữ ID của FallGuard.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -SkipTraining
.\.venv-app\Scripts\python.exe -m scripts.setup_reference
powershell -ExecutionPolicy Bypass -File .\scripts\demo.ps1
```

Sau khi cài, có thể chạy webcam hoặc chọn video riêng trên web. Các video đánh giá, checkpoint tự huấn luyện và nhật ký thực nghiệm là tệp cục bộ. Xem phần chuẩn bị dữ liệu và các lệnh đánh giá bên dưới nếu muốn tái tạo các kết quả đó.

Cập nhật hiệu năng: dashboard dùng `/stream.mjpg` liên tục thay cho lấy JPEG mỗi 500 ms; polling 500 ms chỉ còn dành cho trạng thái. Webcam có luồng thu riêng với một khung mới nhất, timestamp lấy tại lúc thu; khung cũ bị bỏ khi AI chậm. Video file vẫn đọc tuần tự. Overlay FPS đo tốc độ xử lý thật.

`configs/runtime.json` chọn DirectML cho cả RTMO và Transformer. Lượt đo cũ `reports/runtime-provider-benchmark.json` từng chọn Transformer CPU khi RTX 4060 đang dùng khoảng 7.142 MiB VRAM. Kết quả đối chứng mới hơn nằm ở `reports/runtime-recheck.json`. Chạy `scripts/benchmark_runtime.py` để đo trên cấu hình khác. Khởi động lại server và tải lại trang sau khi đổi cấu hình.

Chạy PowerShell trong `D:\Study\Specialized Project 2`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\demo.ps1
```

Mở http://127.0.0.1:8000, chọn **File video → Video mẫu**, rồi nhấn **Bắt đầu**. Danh sách hiển thị các tệp mẫu có trên máy. Với video riêng, chọn **Mở tệp video khác** rồi chọn một tệp MP4 hoặc AVI. FallGuard lưu bản tạm trên máy trong lúc xử lý và xóa bản tạm khi phiên kết thúc. Muốn dùng webcam, chọn Webcam và số camera. Camera không tự mở khi khởi động. Có thể mở dashboard dù model dự báo chưa train hoặc Telegram chưa cấu hình.

### Trình bày với giảng viên

1. Mở **Kết quả mô hình** để chỉ nguồn checkpoint đang chạy và kết quả huấn luyện bản NTU của nhóm.
2. Chọn **File video → Té ngã · thử cảnh báo** và bấm **Bắt đầu**. Mở **Lịch sử cảnh báo** để xem thời điểm và bản ghi của ca ngã.
3. Chuyển sang **Webcam**, nhập `0` và bấm **Bắt đầu**. Đi vài bước, đứng lại và cúi nhặt một vật để trình bày nhãn hành động và FPS. Dùng clip có nhãn ở bước 2 cho tình huống ngã.

Mẫu **Té ngã · thử cảnh báo** là `subject-01-fall-14.mp4`, đã ghi một cảnh báo ở khoảng giây 4,99 trong bộ đối chiếu.

Xem [sơ đồ trạng thái và kịch bản kiểm thử](configs/evaluation-step1.md) khi trình bày điều kiện phát cảnh báo theo điểm rủi ro và mốc 15 giây theo dõi sau cảnh báo.

Đoạn mô tả có thể dùng trong báo cáo:

> Nhóm tham khảo kiến trúc Transformer của repo nền và tự huấn luyện trọng số từ đầu trên dữ liệu khung xương NTU RGB+D 60 2D. Lượt huấn luyện hoàn tất 18 epoch, với checkpoint tốt nhất ở epoch 16 và Macro-F1 validation 0,8118. Trên bộ 18 clip đối chiếu, checkpoint của nhóm phát hiện 4/10 ca ngã và checkpoint repo nền phát hiện 5/10. Cả hai ghi nhận 0/8 clip sinh hoạt bị báo nhầm. Phiên demo dùng checkpoint repo nền để minh họa luồng cảnh báo trên MP4 và xử lý trực tiếp bằng webcam.

### Đo độ đều của webcam

Trong dashboard, chạy **Webcam** rồi bấm **Dừng** để lưu `reports/dashboard-video.json`. Có thể lấy lượt thử riêng 300 khung bằng PowerShell:

```powershell
.\.venv-app\Scripts\python.exe -m fallguard.video --camera 0 --frames 300 --show --report reports/webcam-demo-timing.json
```

`processing_fps` là FPS xử lý trung bình. Trong `frame_timing`, `source_interval_ms` đo khoảng cách giữa dấu thời gian của các khung đã xử lý, dùng đồng hồ thu webcam hoặc timestamp của MP4. `processing_interval_ms` đo thời gian thực giữa hai khung xử lý xong. Cả hai có trung vị, p95 và khoảng dài nhất. `over_observation_gap` đếm khoảng trên nguồn vượt ngưỡng cấu hình, mặc định 250 ms. Báo cáo có một mẫu ít hơn số khung vì mỗi mẫu nằm giữa hai khung.

## Những gì đã chạy thực tế trên laptop

Ngày làm việc 29/11/2026 theo Asia/Saigon. Máy Windows 11 Home 64-bit, Ryzen 7 8745H, RAM 16 GB, RTX 4060 Laptop 8 GB, Radeon 780M. Python báo tên nền tảng `Windows-10-10.0.26300` theo kernel; CIM xác nhận Windows 11 Home. Timestamps trong JSON dùng UTC.

| Phép thử | Kết quả thực đo |
|---|---|
| PyTorch | 2.6.0+cu124; CUDA True; đúng RTX 4060; phép tính CUDA đạt |
| NTU 2D | 705.401.771 byte; 51.146 cửa sổ; train 36.377, validation 14.769 |
| Epoch CUDA, batch 32, worker 0 | train 60,58 s; train + validation 76,12 s |
| RAM tiến trình train đỉnh | 1,43 GiB; RAM hệ thống khả dụng thấp nhất khoảng 3,07 GiB |
| VRAM PyTorch | allocated đỉnh 52,11 MiB; reserved đỉnh 72 MiB; không phải tổng VRAM toàn hệ thống |
| Transformer mới | Macro-F1 validation 0,7592; chưa có tập test độc lập |
| ONNX/PyTorch | max absolute error 5,96e-7 trên một cửa sổ validation thật |
| Repo gốc, video người thật | 100 frames; 287 pose observations; 17,06 FPS; frame processing trung bình 57,62 ms |
| Luồng mới, model gốc | 100 frames; 346 pose observations; 34,34 FPS; pose + action inference trung bình 25,86 ms |
| Luồng mới, checkpoint mới một epoch | 100 frames; 346 pose observations; 11,99 FPS; inference trung bình 79,83 ms; chưa chọn để triển khai |
| Logistic Regression CPU | 249 người: 153 không ngã, 96 ngã; OOF ROC-AUC 0,5498, Brier 0,23750 |
| Baseline tỷ lệ train từng fold | Brier 0,23693; mô hình hai biến chưa vượt baseline |
| Dashboard HTTP thật | mở MP4, JPEG, tạo hồ sơ, bắt đầu/kết thúc gait, lưu SQLite, dừng worker: đạt |

Các lượt benchmark không đồng thời, luồng mới không thực hiện toàn bộ chức năng của repo gốc; không coi chênh lệch FPS là so sánh thuật toán có kiểm soát. Video OpenCV 10 FPS được chuyển sang MP4, dài 20 giây; đây là clip đi bộ, không dùng để công bố recall té ngã. Clip `sample_fall.mp4` tìm thấy ở CareSense-AI là hoạt hình khung xương; lượt thử đó không phát hiện người và không phải bằng chứng nhận diện té ngã.

Log: `reports/hardware-train.json`, `reports/ntu-preflight.json`, `reports/reference-real-video.json`, `reports/new-video-smoke.json`, `reports/new-checkpoint-video.json`, `reports/dashboard-smoke.json`. Báo cáo model: `checkpoints/benchmark/report.json`, `checkpoints/benchmark/best.onnx.parity.json`, `checkpoints/risk/report.json`, `checkpoints/risk/oof.csv`.

## Môi trường và cấu hình

Ở lượt tối ưu cũ, webcam DirectML 90 khung đạt 2,64 FPS và thời gian suy luận trung bình 367 ms. Một lượt kiểm tra ảnh trên RTMO CPU đạt median 150,4 ms và p95 176,2 ms. Có thể lặp lại cấu hình RTMO GPU + Transformer CPU với `--config configs/runtime-gpu.json`. Các số này phụ thuộc vào tải máy lúc đo.

Ứng dụng: `.venv-app` Python 3.11 + ONNX Runtime DirectML, CPU fallback. Train: `.venv-train` Python 3.11 + PyTorch CUDA, scikit-learn CPU, ONNX Runtime CPU chỉ để kiểm tra export. Không cài chung các biến thể ONNX Runtime trong cùng môi trường. `.venv` chỉ là môi trường bootstrap uv; không chọn nó làm interpreter ứng dụng.

Trên máy mới có Python 3.11:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Hoặc truyền `-Python 'C:\duong-dan\python.exe'`. Script setup là hướng dẫn tái cài; lần này đã cài và kiểm tra từng bước tương đương bằng uv. Các phiên bản thực tế được lưu trong `requirements-app.lock.txt` và `requirements-train.lock.txt`; torch CUDA cần index riêng trong script.

PyCharm: Settings → Project → Python Interpreter → Add Local Interpreter → Existing, chọn `.venv-app\Scripts\python.exe`; cấu hình chạy train chọn `.venv-train\Scripts\python.exe`. Working directory là thư mục gốc workspace.

```powershell
.\.venv-app\Scripts\python.exe -m fallguard.video --video data/samples/walking.mp4 --frames 100 --output data/samples/demo-output.mp4
.\.venv-app\Scripts\python.exe -m fallguard.video --camera 0 --show --notify
.\.venv-app\Scripts\python.exe -m fallguard.video --video data/samples/walking.mp4 --config configs/runtime-benchmark.json --frames 100
```

Webcam và chuông thật chưa được thử trong lượt làm việc này. HTTP/dashboard đã được kiểm tra qua endpoint thật; chưa kiểm tra giao diện bằng trình duyệt tự động.

## NTU và benchmark

Nguồn chính thức: [MMAction2 skeleton](https://mmaction2.readthedocs.io/en/latest/dataset_zoo/skeleton.html). Chỉ tải `ntu60_2d.pkl`, không RGB, depth hoặc 3D. `configs/train.json` cho phép chọn dataset/checkpoint trên ổ khác; các tham số CLI bên dưới cũng ghi đè được. Chỉ đọc pickle từ nguồn tin cậy.

```powershell
.\.venv-app\Scripts\python.exe scripts/download_data.py ntu --directory 'D:\datasets\ntu'
.\.venv-train\Scripts\python.exe -m fallguard.prepare --dataset-dir 'D:\datasets\ntu' --check-only
.\.venv-train\Scripts\python.exe -m fallguard.prepare --dataset-dir 'D:\datasets\ntu'
powershell -ExecutionPolicy Bypass -File scripts/check-gpu.ps1
powershell -ExecutionPolicy Bypass -File scripts/benchmark.ps1 -DatasetDir 'D:\datasets\ntu' -CheckpointDir 'D:\checkpoints\run-02'
```

Trong workspace hiện tại dữ liệu đã chuẩn bị, không cần tải/chuyển lại. Chọn thư mục checkpoint mới để tránh ghi đè. Chuyển dữ liệu kiểm tra RAM/đĩa trước `pickle.load`, đếm chính xác cửa sổ rồi ghi memory-map; không `np.stack` toàn bộ dữ liệu. Đây là ước lượng bảo thủ, không bảo đảm cho mọi file pickle. Khi thiếu RAM, đóng ứng dụng khác rồi chạy lại. Không có CPU fallback âm thầm.

Contract train/runtime: COCO-17, 30 mẫu, 15 Hz, nguyên thứ tự 10 lớp trong `fallguard/common.py`; chuẩn hóa chung ở `features.py`, giữ quỹ đạo theo toàn cửa sổ. Mô hình dùng phép chiếu không gian và Transformer thời gian tương đương kiến trúc repo. Chuẩn bị dữ liệu viết mới, giữ ánh xạ hoạt động tham khảo, có nhãn suy ra `lying/immobile` từ đoạn cuối ngã; không coi đây là nhãn tư thế nằm được gán tay. Phiên bản mới không tái tạo toàn bộ augmentation/rotated poses của repo. Chia official xsub và kiểm tra không trùng subject; validation dùng chọn checkpoint nên không phải independent test.

Lượt huấn luyện chính thức dùng batch 32/worker 0 trên RTX 4060 và hoàn tất **18/20 epoch** trước khi tiến trình dừng. Tổng thời gian các epoch đã ghi là **27 phút 06 giây**, mỗi epoch có **36.377** cửa sổ train và **14.769** cửa sổ validation. Checkpoint tốt nhất ở **epoch 16**, Macro-F1 validation **0,8118**. Đã xuất ONNX từ `best.pt` với sai số tuyệt đối tối đa **7,15e-7** so với PyTorch trên một cửa sổ validation. Kiểm tra thêm 16 mẫu cho sai số DirectML/CPU tối đa **9,54e-7**. Số đo RAM/VRAM đỉnh của lượt chính chưa được ghi trước khi tiến trình kết thúc. Xem `checkpoints/official-20-epochs/main/report.json` và `reports/ntu-official-runtime-smoke.json`.

Để lặp lại cấu hình 20 epoch, chọn thư mục checkpoint mới:

```powershell
.\.venv-train\Scripts\python.exe -m fallguard.train --config configs/train-main.json --checkpoint-dir checkpoints/official-repeat --benchmark-report checkpoints/benchmark/report.json --export
```

Đối chiếu checkpoint NTU bằng cấu hình chạy thử riêng:

```powershell
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-step1-v3.csv --out reports/evaluation-initial-repo-risk-dedup
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-step1-v3.csv --config configs/runtime-ntu-candidate.json --out reports/evaluation-initial-ntu-dedup
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-gmdcsa-holdout.csv --out reports/evaluation-gmdcsa-repo-risk-dedup
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-gmdcsa-holdout.csv --config configs/runtime-ntu-candidate.json --out reports/evaluation-gmdcsa-ntu-dedup
```

| Bộ clip | Repo nền | NTU epoch 16 | Clip không ngã bị báo nhầm |
|---|---:|---:|---:|
| 10 clip ban đầu | 1/4 ca ngã | 0/4 ca ngã | 0/6 với cả hai |
| 8 clip GMDCSA-24 bổ sung | 4/6 ca ngã | 4/6 ca ngã | 0/2 với cả hai |

NTU xử lý khoảng 39,72–41,99 FPS, repo nền khoảng 31,74–32,43 FPS tính theo tổng số khung và thời gian xử lý từng bộ MP4. Chọn checkpoint repo nền cho demo vì phát hiện được ca MCFD. Clip `subject-02-fall-02.mp4` trước đó tạo hai sự kiện cách nhau khoảng 32 ms. Sau khi lọc trùng, mỗi checkpoint tạo một sự kiện và số clip phát hiện được giữ nguyên. Xem `reports/ntu-checkpoint-comparison-after-dedup.json`. Các kết quả mô tả bộ clip đã chạy và hiệu năng trên laptop ở lượt đo này.

## Nghiên cứu 12 tháng

[Dataset Al Abiad DOI](https://doi.org/10.57745/NTQLDA), version 2.0 phát hành 15/10/2025; [bài báo](https://aging.jmir.org/2023/1/e49587/). Dữ liệu tải về gồm `data_JMIR_Paper_2023-1.tab`, `acronyms.md`, notebook và readme trong `data/alabiad`. Metadata gốc ở `reports/alabiad-metadata.json`. Bản phát hành hiện tại có 275 dòng, không phải 301. Đọc đúng định dạng export một trường chứa các giá trị ngăn bằng dấu chấm phẩy.

Hai biến: `Cadence` bước/phút; `Cov_stridetime` phần trăm. Nhãn `nb_falls >= 1`, chỉ giữ `follow_up == 365`: 249 người, loại 26 dòng theo dõi ngắn, kể cả người đã ngã; có nguy cơ sai lệch chọn mẫu, được ghi trong báo cáo. Không biến thiếu follow-up thành không ngã. Không có cột mã người tham gia trong release; dùng chỉ số dòng ổn định vì nguồn công bố một dòng tổng hợp/người. Không thể kiểm tra người trùng danh tính ngoài thông tin release; kiểm tra dòng trùng thực tế là 0.

Nested StratifiedGroupKFold: imputer/scaler/Logistic Regression fit trong train fold; chọn C bằng Brier trong inner CV. Lưu OOF, fold memberships, bảng calibration, hash nguồn, đơn vị và pipeline. Đây là mô hình hai biến mới, không tái tạo hồi quy negative-binomial của notebook tác giả.

```powershell
.\.venv-train\Scripts\python.exe -m fallguard.risk train
.\.venv-train\Scripts\python.exe -m fallguard.risk evaluate
.\.venv-train\Scripts\python.exe -m fallguard.risk predict --cadence 108.79 --cv-percent 3.016
```

Lệnh predict chỉ dành cho tổng hợp cảm biến đeo đúng miền nghiên cứu. Dashboard camera không hiển thị xác suất cá nhân.

## Cảnh báo, dáng đi và giới hạn

`ReferencePipeline` nhận sự kiện từ repo tham chiếu rồi lưu và gửi qua `Dispatcher`. Mốc 15 giây trên dashboard dùng để theo dõi sau cảnh báo. CLI đối chứng dùng `--config configs/runtime-immobile-15s.json` để chạy `Pipeline → FallGate` và xác nhận khi quan sát bất động liên tục hơn 15 giây. Video dùng PTS với CFR dự phòng. Webcam dùng đồng hồ đơn điệu.

Chế độ điểm rủi ro lọc cảnh báo trùng ở lớp lưu và gửi. Trong khoảng 0,25 giây, hai cảnh báo từ hai track được coi là cùng quan sát khi khung bao có IoU từ 0,75 và các khớp hợp lệ trùng sát về vị trí. Bộ lọc dùng pose mới đo. Kiểm thử xác nhận hai track có khung bao trùng nhưng khớp ở vị trí khác vẫn có sự kiện riêng.

Chế độ bất động dùng Hungarian/IoU. Chế độ điểm rủi ro dùng ByteTrack của repo tham chiếu. Che khuất dài hoặc đổi góc có thể làm mất dấu. Chuông và Telegram chạy ngoài luồng video. Ở chế độ điểm rủi ro, cảnh báo Telegram đính kèm một ảnh tại thời điểm phát hiện. Ảnh dùng vùng đầu đã làm mờ từ pipeline tham chiếu và viền đỏ cho người cần kiểm tra. Ảnh được giữ trong bộ nhớ để gửi, còn SQLite lưu thông tin sự kiện và trạng thái gửi. Nếu ảnh bị từ chối, ứng dụng thử gửi văn bản và ghi **Đã gửi văn bản** nếu thành công. Nút **Gửi tin thử** kiểm tra kết nối bằng văn bản.

### Bật Telegram trên dashboard

Tạo bot bằng `/newbot` trong [@BotFather](https://core.telegram.org/bots/features#botfather), rồi mở chat riêng với bot và gửi `/start`. Gọi [`getUpdates`](https://core.telegram.org/bots/api#getupdates) bằng token của bot và lấy `message.chat.id` của tin nhắn vừa gửi. Lưu hai giá trị trong tệp `.env` ở thư mục gốc, hoặc đặt chúng trong môi trường PowerShell trước khi mở ứng dụng.

```dotenv
TELEGRAM_BOT_TOKEN=TOKEN_CUA_BAN
TELEGRAM_CHAT_ID=CHAT_ID_CUA_BAN
```

1. Khởi động lại dashboard. Mở **Thông báo** và bấm **Gửi tin thử** để kiểm tra bot và chat đích.
2. Bật **Gửi tin nhắn Telegram** rồi bấm **Lưu cài đặt**. Kênh **Phát chuông trên máy** dùng ba tiếng tăng dần trên Windows. Bấm **Nghe thử chuông** để nghe âm này trên máy chạy FallGuard.
3. Ở **Giám sát**, bật **Bật thông báo cho phiên** trước khi bấm **Bắt đầu**. Kết quả gửi nằm ở cột **Telegram** trong **Lịch sử cảnh báo**.

Dashboard lưu lựa chọn kênh, kết quả gửi thử và tóm tắt từng phiên đã kết thúc vào `data/events.sqlite3`. Mục lịch sử phiên hiển thị nguồn, số khung đã xử lý, FPS và số cảnh báo. Token và chat ID đọc từ cấu hình cục bộ. Tệp `.env` đã nằm trong `.gitignore`. Lượt kiểm thử dùng phản hồi Bot API mô phỏng. Với CLI, chọn `telegram: true` trong cấu hình đang chạy và dùng `--notify`.

### Đối chiếu dáng đi từ camera

Xem [quy trình quay, đánh dấu và chạy đối chiếu các lượt đi mới](configs/gait-validation-protocol.md). Công cụ đánh dấu tạo manifest và lưu mã người theo từng lượt để tổng hợp độ lặp lại.

Bộ đo ước lượng hướng đi từ chuyển động hông, sau đó tìm thời điểm cổ chân tiến xa nhất theo hướng đi so với hông. Mốc ước lượng cần có chân tiến về trước rõ ràng và chuyển động đủ lớn của hông. Khi thiếu khớp đáng tin hoặc timestamp gián đoạn, bộ đo xử lý từng đoạn quan sát riêng. Lượt kiểm tra thăm dò đối chiếu từng bên chân với mốc đánh dấu qua từng khung hình bằng cùng pipeline và bộ đo mà dashboard sử dụng.

```powershell
.\.venv-app\Scripts\python.exe -m scripts.evaluate_gait
```

| Đoạn kiểm tra | Mốc đánh dấu | Kết quả theo hướng đi |
|---|---:|---|
| MCFD đi bộ, 4,37 giây | 8 | Khớp 8/8 đúng chân trong dung sai 0,2 giây, không báo dư. Sai số thời điểm tiếp đất trung bình 0,067 giây và sai số thời gian chu kỳ 0,078 giây trên 6 chu kỳ khớp. Nhịp bước 109,9 bước/phút, sai số CV 1,83 điểm phần trăm. |
| URFD đi ngắn trước khi ngồi xuống | 4 | Khớp 1/4, bỏ sót 3 và báo dư 1. Đoạn quá ngắn để tính nhịp bước hoặc CV theo tiêu chí của lượt đo. |
| GMDCSA-24 ngồi yên | 0 | 0 mốc báo dư. |

Trên hai đoạn MCFD và GMDCSA-24, cách dùng đỉnh dọc theo trục ảnh trước đây ghi lần lượt 15 và 8 mốc. Hai đoạn này được dùng để phát triển bộ đo theo hướng đi. Đoạn URFD được thêm để kiểm tra trên video khác. [Báo cáo bộ đo cũ](reports/gait-validation-vertical-peaks.json) · [Ảnh đối chiếu mốc tiếp đất MCFD](reports/gait-validation-contact-frames.jpg)

Nếu ít nhất 25% khoảng cách giữa các mốc liên tiếp ngắn hơn 0,25 giây, lượt đo được đánh dấu **Mốc bước không ổn định** và để trống cadence cùng CV. Cần nhiều lượt đi độc lập, lặp lại theo từng người và góc quay để đánh giá khả năng sử dụng các chỉ số từ camera. [Manifest](configs/gait-validation-pilot.json) · [Báo cáo hiện tại](reports/gait-validation-pilot.json)

## Kiểm thử và đánh giá tiếp

```powershell
.\.venv-app\Scripts\python.exe -m pytest tests --ignore=tests/test_risk.py -q
.\.venv-train\Scripts\python.exe -m pytest tests/test_risk.py -q
.\.venv-app\Scripts\python.exe -m fallguard.evaluate --manifest configs/evaluation-example.csv
```

Đã đạt 30 test ứng dụng và 2 test risk. Kiểm thử tự động dùng dữ liệu mô phỏng cho mốc 15 giây, mất dấu, đứng dậy, theo dõi nhiều người, gửi lặp, lỗi mạng và mốc bước. Các manifest đánh giá video có `dataset,path,is_fall,fall_at_seconds,action` và lưu thời lượng sau ngã khi có. `configs/evaluation-step1.md` mô tả bộ clip hiện có và giới hạn của chúng. Báo cáo tách chỉ số hành động, phát cảnh báo và hiệu năng video.

Lệnh đánh giá manifest toàn clip đã hoàn tất: dự đoán majority `walking`, không có cảnh báo trên một clip âm tính; recall không xác định vì không có clip ngã. Lượt này chỉ đạt 5,45 FPS, inference trung bình 180,26 ms (`reports/evaluation/summary.json`). Hiệu năng biến động đáng kể giữa các lượt; chưa xác định nguyên nhân và chưa thể kết luận đạt mục tiêu 30 FPS ổn định. Khi đánh giá lại, dừng các phiên ứng dụng khác trước để đo độc lập.

## File nên đọc khi bảo vệ

- `fallguard/events.py`, `pipeline.py`, `notifications.py`: điều kiện xác nhận và gửi.
- `features.py`, `prepare.py`, `model.py`, `train.py`: contract, chia tập, train, export, benchmark.
- `risk.py` và `checkpoints/risk/report.json`: schema, censoring, nested CV, kết quả thật.
- `gait.py`, `storage.py`, `app.py`: phép đo thăm dò, hồ sơ SQLite và dashboard.

## Nguồn và điều kiện sử dụng

[Repo QuocCuong66](https://github.com/QuocCuong66/Project-monitoring-model) được cài riêng ở `reference/Project-monitoring-model`. Bản sửa dùng cho FallGuard nằm trong `third_party/reference-tracking.patch`. [Giấy phép MIT của mã tham chiếu](third_party/Project-monitoring-model-LICENSE.txt). RTMO-s từ OpenMMLab MMPose dùng Apache-2.0 theo README nguồn. Checkpoint NTU và dataset NTU dành cho nghiên cứu phi thương mại theo nguồn. Dataset Al Abiad có metadata giấy phép Etalab 2.0. Video minh họa từ OpenCV `samples/data/vtest.avi` dùng cho smoke test.
